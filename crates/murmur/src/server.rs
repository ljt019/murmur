//! OpenAI-compatible HTTP server with streaming audio & word-level timestamp endpoints:
//! - `POST /v1/audio/speech` (OpenAI-compatible streaming & non-streaming TTS)
//! - `POST /dev/captioned_speech` (Kokoro-FastAPI compatible JSON & streaming NDJSON with word timestamps)
//! - `POST /dev/phonemize`
//! - `POST /dev/generate_from_phonemes`
//! - `GET  /v1/audio/voices`, `GET /v1/models`, `GET /health`, `GET /metrics`

use crate::audio::{
    AudioFormat, StreamingEncoder, encode_full, encode_pcm_bytes, f32_to_i16,
    trim_silence_and_adjust_timestamps, wav_header,
};
use crate::config::{KokoroConfig, SAMPLE_RATE};
use crate::engine::KokoroEngine;
use crate::g2p::{
    NormalizationOptions, PhonemeChunk, WordTimestamp, chunk_english_text, join_timestamps,
};
use crate::voices::{VoiceManager, VoicePack, is_british, is_supported_model_name};
use anyhow::Result;
use axum::{
    Json, Router,
    body::Body,
    extract::State,
    http::{HeaderMap, HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use parking_lot::Mutex;
use prometheus_client::{
    encoding::{EncodeLabelSet, text::encode as encode_prometheus},
    metrics::{counter::Counter, family::Family, gauge::Gauge, histogram::Histogram},
    registry::Registry,
};
use serde::{Deserialize, Serialize};
use std::ops::ControlFlow;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::time::{Duration, Instant};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc};
use tokio::task::JoinError;
use tokio_stream::wrappers::ReceiverStream;
use tower_http::{
    catch_panic::CatchPanicLayer,
    limit::RequestBodyLimitLayer,
    request_id::{MakeRequestUuid, PropagateRequestIdLayer, SetRequestIdLayer},
    timeout::TimeoutLayer,
    trace::TraceLayer,
};
use tracing::{error, info};

const MAX_REQUEST_BODY_BYTES: usize = 1024 * 1024; // 1 MiB
const METADATA_ROUTE_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_CONCURRENT_SYNTH: usize = 32;
const OPENMETRICS_CONTENT_TYPE: &str = "application/openmetrics-text; version=1.0.0; charset=utf-8";

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct RequestLabels {
    endpoint: &'static str,
    format: &'static str,
    stream: &'static str,
}

pub struct ServerMetrics {
    registry: Registry,
    requests: Family<RequestLabels, Counter>,
    chunks: Counter,
    audio_seconds: Counter<f64, AtomicU64>,
    inference_seconds: Counter<f64, AtomicU64>,
    in_flight: Gauge,
    chunk_inference_seconds: Histogram,
    chunk_rtf: Histogram,
    queue_wait_seconds: Histogram,
    time_to_first_audio_seconds: Histogram,
}

impl Default for ServerMetrics {
    fn default() -> Self {
        let mut registry = Registry::default();
        let latency_buckets = [
            0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0,
        ];
        let rtf_buckets = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0];

        let requests = Family::<RequestLabels, Counter>::default();
        let chunks = Counter::default();
        let audio_seconds = Counter::<f64, AtomicU64>::default();
        let inference_seconds = Counter::<f64, AtomicU64>::default();
        let in_flight = Gauge::default();
        let chunk_inference_seconds = Histogram::new(latency_buckets);
        let chunk_rtf = Histogram::new(rtf_buckets);
        let queue_wait_seconds = Histogram::new(latency_buckets);
        let time_to_first_audio_seconds = Histogram::new(latency_buckets);

        registry.register(
            "murmur_requests",
            "Total synthesis requests received",
            requests.clone(),
        );
        registry.register(
            "murmur_chunks",
            "Total text chunks synthesized",
            chunks.clone(),
        );
        registry.register(
            "murmur_audio_seconds",
            "Total seconds of audio generated",
            audio_seconds.clone(),
        );
        registry.register(
            "murmur_inference_seconds",
            "Total GPU inference seconds",
            inference_seconds.clone(),
        );
        registry.register(
            "murmur_in_flight_requests",
            "Currently active synthesis requests",
            in_flight.clone(),
        );
        registry.register(
            "murmur_chunk_inference_duration_seconds",
            "Per-chunk GPU inference latency in seconds",
            chunk_inference_seconds.clone(),
        );
        registry.register(
            "murmur_chunk_rtf",
            "Per-chunk real-time factor (inference_s / audio_s)",
            chunk_rtf.clone(),
        );
        registry.register(
            "murmur_engine_queue_wait_seconds",
            "Time spent waiting to acquire the GPU engine lock",
            queue_wait_seconds.clone(),
        );
        registry.register(
            "murmur_time_to_first_audio_seconds",
            "Streaming latency from request arrival to first encoded audio chunk",
            time_to_first_audio_seconds.clone(),
        );

        Self {
            registry,
            requests,
            chunks,
            audio_seconds,
            inference_seconds,
            in_flight,
            chunk_inference_seconds,
            chunk_rtf,
            queue_wait_seconds,
            time_to_first_audio_seconds,
        }
    }
}

impl ServerMetrics {
    fn record_request(&self, endpoint: &'static str, fmt: AudioFormat, stream: bool) {
        self.requests
            .get_or_create(&RequestLabels {
                endpoint,
                format: fmt.extension(),
                stream: if stream { "true" } else { "false" },
            })
            .inc();
    }

    fn record_chunk(&self, wait_s: f64, infer_s: f64, audio_samples: usize) {
        let audio_s = audio_samples as f64 / SAMPLE_RATE as f64;
        self.chunks.inc();
        self.audio_seconds.inc_by(audio_s);
        self.inference_seconds.inc_by(infer_s);
        self.queue_wait_seconds.observe(wait_s);
        self.chunk_inference_seconds.observe(infer_s);
        if audio_s > 0.0 {
            self.chunk_rtf.observe(infer_s / audio_s);
        }
    }

    fn record_ttfa(&self, ttfa_s: f64) {
        self.time_to_first_audio_seconds.observe(ttfa_s);
    }

    fn track_in_flight(&self) -> InFlightGuard {
        self.in_flight.inc();
        InFlightGuard {
            gauge: self.in_flight.clone(),
        }
    }

    fn render(&self) -> String {
        let mut buf = String::new();
        let _ = encode_prometheus(&mut buf, &self.registry);
        buf
    }
}

struct InFlightGuard {
    gauge: Gauge,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.gauge.dec();
    }
}

pub struct AppState {
    pub engine: Mutex<KokoroEngine>,
    /// Immutable metadata copied out of `KokoroEngine` at startup so `/health` and
    /// `/dev/phonemize` never block Tokio async workers on the GPU mutex.
    pub config: Arc<KokoroConfig>,
    pub arch: String,
    pub quant: &'static str,
    pub voices: VoiceManager,
    pub default_voice: String,
    pub metrics: ServerMetrics,
    pub permits: Arc<Semaphore>,
}

impl AppState {
    pub fn new(engine: KokoroEngine, voices: VoiceManager, default_voice: String) -> Self {
        let config = Arc::new(engine.config.clone());
        let arch = engine.gpu_info.arch.clone();
        let quant = engine.quant_mode().name();
        Self {
            engine: Mutex::new(engine),
            config,
            arch,
            quant,
            voices,
            default_voice,
            metrics: ServerMetrics::default(),
            permits: Arc::new(Semaphore::new(MAX_CONCURRENT_SYNTH)),
        }
    }
}

struct ApiError {
    status: StatusCode,
    code: &'static str,
    message: String,
}

impl ApiError {
    fn bad_request(code: &'static str, msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            code,
            message: msg.into(),
        }
    }

    fn busy() -> Self {
        Self {
            status: StatusCode::SERVICE_UNAVAILABLE,
            code: "server_busy",
            message: "Too many concurrent synthesis requests".to_string(),
        }
    }
}

impl From<anyhow::Error> for ApiError {
    fn from(e: anyhow::Error) -> Self {
        error!("inference error: {e:#}");
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            code: "inference_error",
            message: e.to_string(),
        }
    }
}

impl From<JoinError> for ApiError {
    fn from(e: JoinError) -> Self {
        error!("worker join error: {e}");
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            code: "join_error",
            message: e.to_string(),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let err_type = if self.status.is_server_error() {
            "server_error"
        } else {
            "invalid_request_error"
        };
        let body = serde_json::json!({
            "error": {
                "code": self.code,
                "message": self.message,
                "type": err_type,
            }
        });
        (self.status, Json(body)).into_response()
    }
}

#[derive(Debug, Deserialize)]
#[serde(default)]
pub struct SpeechRequest {
    pub model: String,
    pub input: String,
    pub voice: Option<String>,
    pub response_format: String,
    pub speed: f32,
    pub stream: bool,
    pub lang_code: Option<String>,
    pub volume_multiplier: f32,
    pub normalization_options: NormalizationOptions,
    pub return_timestamps: bool,
}

impl Default for SpeechRequest {
    fn default() -> Self {
        Self {
            model: "kokoro".to_string(),
            input: String::new(),
            voice: None,
            response_format: "mp3".to_string(),
            speed: 1.0,
            stream: true,
            lang_code: None,
            volume_multiplier: 1.0,
            normalization_options: NormalizationOptions::default(),
            return_timestamps: true,
        }
    }
}

#[derive(Debug, Serialize)]
struct CaptionedSpeechResponse {
    audio: String,
    audio_format: String,
    timestamps: Vec<WordTimestamp>,
}

#[derive(Debug, Deserialize)]
struct PhonemizeRequest {
    text: String,
    #[serde(default = "default_lang")]
    language: String,
}

fn default_lang() -> String {
    "a".to_string()
}

#[derive(Debug, Serialize)]
struct PhonemizeResponse {
    phonemes: String,
    tokens: Vec<i32>,
}

#[derive(Debug, Deserialize)]
struct GenerateFromPhonemesRequest {
    phonemes: String,
    #[serde(default)]
    voice: Option<String>,
    #[serde(default = "default_speed")]
    speed: f32,
}

fn default_speed() -> f32 {
    1.0
}

struct PreparedSpeech {
    pack: VoicePack,
    fmt: AudioFormat,
    chunks: Vec<PhonemeChunk>,
    speed: f32,
    volume_multiplier: f32,
    return_timestamps: bool,
    stream: bool,
    _permit: OwnedSemaphorePermit,
}

fn validate_speed(speed: f32) -> Result<(), ApiError> {
    if !(0.25..=4.0).contains(&speed) {
        return Err(ApiError::bad_request(
            "invalid_speed",
            format!("speed must be in [0.25, 4.0], got {speed}"),
        ));
    }
    Ok(())
}

/// Validates request parameters, acquires a bounded synthesis permit, and runs both voice
/// resolution (potentially downloading from HF) and CPU/neural G2P on a blocking thread.
async fn prepare_speech(
    state: &Arc<AppState>,
    req: SpeechRequest,
) -> Result<PreparedSpeech, ApiError> {
    if !is_supported_model_name(&req.model) {
        return Err(ApiError::bad_request(
            "invalid_model",
            format!("Unsupported model: {}", req.model),
        ));
    }
    if req.input.trim().is_empty() {
        return Err(ApiError::bad_request(
            "empty_input",
            "Input text cannot be empty",
        ));
    }
    validate_speed(req.speed)?;
    if !(0.0..=10.0).contains(&req.volume_multiplier) {
        return Err(ApiError::bad_request(
            "invalid_volume",
            format!(
                "volume_multiplier must be in [0.0, 10.0], got {}",
                req.volume_multiplier
            ),
        ));
    }
    let fmt = AudioFormat::parse(&req.response_format)
        .map_err(|e| ApiError::bad_request("invalid_format", e.to_string()))?;
    let permit = Arc::clone(&state.permits)
        .try_acquire_owned()
        .map_err(|_| ApiError::busy())?;

    let voice_expr = req.voice.unwrap_or_else(|| state.default_voice.clone());
    let lang_code = req.lang_code;
    let input = req.input;
    let norm_opts = req.normalization_options;
    let state_bg = Arc::clone(state);

    let (pack, chunks) = tokio::task::spawn_blocking(
        move || -> Result<(VoicePack, Vec<PhonemeChunk>), ApiError> {
            let (resolved_name, pack) = state_bg
                .voices
                .get(&voice_expr)
                .map_err(|e| ApiError::bad_request("invalid_voice", e.to_string()))?;
            let british = is_british(lang_code.as_deref(), &resolved_name);
            let chunks = chunk_english_text(&input, british, &norm_opts);
            if chunks.is_empty() {
                return Err(ApiError::bad_request(
                    "no_speakable_text",
                    "Input produced no speakable phonemes",
                ));
            }
            Ok((pack, chunks))
        },
    )
    .await??;

    Ok(PreparedSpeech {
        pack,
        fmt,
        chunks,
        speed: req.speed,
        volume_multiplier: req.volume_multiplier,
        return_timestamps: req.return_timestamps,
        stream: req.stream,
        _permit: permit,
    })
}

struct SynthChunkOut {
    idx: usize,
    pcm: Vec<i16>,
    timestamps: Vec<WordTimestamp>,
}

/// Shared per-chunk GPU synthesis, metrics, silence trimming, and cumulative timestamp offset
/// pipeline used by all streaming and non-streaming endpoints.
fn synthesize_chunks(
    state: &AppState,
    prep: &PreparedSpeech,
    want_ts: bool,
    mut is_cancelled: impl FnMut() -> bool,
    mut on_chunk: impl FnMut(SynthChunkOut) -> Result<ControlFlow<()>>,
) -> Result<()> {
    let total = prep.chunks.len();
    let mut offset_s = 0.0f64;

    for (idx, chunk) in prep.chunks.iter().enumerate() {
        if is_cancelled() {
            return Ok(());
        }
        let ref_s = prep.pack.style_for_len(chunk.phonemes.chars().count());
        let wait_t0 = Instant::now();
        let mut eng = state.engine.lock();
        let wait_s = wait_t0.elapsed().as_secs_f64();
        if is_cancelled() {
            return Ok(());
        }
        let infer_t0 = Instant::now();
        let out = eng.forward_phonemes(&chunk.phonemes, ref_s, prep.speed, false, false)?;
        let infer_s = infer_t0.elapsed().as_secs_f64();
        drop(eng);
        state.metrics.record_chunk(wait_s, infer_s, out.audio.len());

        let mut chunk_ts = if want_ts {
            join_timestamps(&chunk.tokens, &out.pred_dur)
        } else {
            Vec::new()
        };
        let pcm = f32_to_i16(&out.audio, prep.volume_multiplier);
        let trimmed = trim_silence_and_adjust_timestamps(
            &pcm,
            &chunk.graphemes,
            prep.speed,
            idx + 1 == total,
            want_ts.then_some(chunk_ts.as_mut_slice()),
        );
        if want_ts {
            for ts in &mut chunk_ts {
                ts.start_time = ((ts.start_time + offset_s) * 1000.0).round() / 1000.0;
                ts.end_time = ((ts.end_time + offset_s) * 1000.0).round() / 1000.0;
            }
            offset_s += trimmed.len() as f64 / SAMPLE_RATE as f64;
        }
        if on_chunk(SynthChunkOut {
            idx,
            pcm: trimmed,
            timestamps: chunk_ts,
        })?
        .is_break()
        {
            return Ok(());
        }
    }
    Ok(())
}

fn audio_headers(fmt: AudioFormat, streaming: bool) -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static(fmt.content_type()),
    );
    headers.insert(
        header::CONTENT_DISPOSITION,
        HeaderValue::from_str(&format!("attachment; filename=speech.{}", fmt.extension()))
            .expect("valid ASCII header"),
    );
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    if streaming {
        headers.insert("x-accel-buffering", HeaderValue::from_static("no"));
    }
    headers
}

async fn handle_speech(
    State(state): State<Arc<AppState>>,
    Json(req): Json<SpeechRequest>,
) -> Result<Response, ApiError> {
    let req_t0 = Instant::now();
    let prep = prepare_speech(&state, req).await?;
    state
        .metrics
        .record_request("/v1/audio/speech", prep.fmt, prep.stream);
    let in_flight = state.metrics.track_in_flight();

    if !prep.stream {
        let state_bg = Arc::clone(&state);
        let fmt = prep.fmt;
        let bytes = tokio::task::spawn_blocking(move || -> Result<Vec<u8>> {
            let _guard = in_flight;
            let mut all_pcm = Vec::new();
            synthesize_chunks(
                &state_bg,
                &prep,
                false,
                || false,
                |chunk| {
                    all_pcm.extend_from_slice(&chunk.pcm);
                    Ok(ControlFlow::Continue(()))
                },
            )?;
            encode_full(&all_pcm, fmt)
        })
        .await??;
        return Ok((StatusCode::OK, audio_headers(fmt, false), bytes).into_response());
    }

    // Streaming audio response
    let (tx, rx) = mpsc::channel::<Result<Vec<u8>, std::io::Error>>(8);
    let state_bg = Arc::clone(&state);
    let fmt = prep.fmt;

    tokio::task::spawn_blocking(move || {
        let _guard = in_flight;
        let mut enc = match StreamingEncoder::new(fmt) {
            Ok(e) => e,
            Err(e) => {
                let _ = tx.blocking_send(Err(std::io::Error::other(e.to_string())));
                return;
            }
        };
        let hdr = enc.header();
        if !hdr.is_empty() && tx.blocking_send(Ok(hdr)).is_err() {
            return;
        }
        let mut sent_first_audio = false;
        let res = synthesize_chunks(
            &state_bg,
            &prep,
            false,
            || tx.is_closed(),
            |chunk| {
                let bytes = enc.push(&chunk.pcm)?;
                if !bytes.is_empty() {
                    if !sent_first_audio {
                        state_bg.metrics.record_ttfa(req_t0.elapsed().as_secs_f64());
                        sent_first_audio = true;
                    }
                    if tx.blocking_send(Ok(bytes)).is_err() {
                        return Ok(ControlFlow::Break(()));
                    }
                }
                Ok(ControlFlow::Continue(()))
            },
        );
        if let Err(e) = res {
            error!("stream inference failed: {e:#}");
            let _ = tx.blocking_send(Err(std::io::Error::other(e.to_string())));
            return;
        }
        if tx.is_closed() {
            return;
        }
        match enc.finish() {
            Ok(tail) if !tail.is_empty() => {
                if !sent_first_audio {
                    state_bg.metrics.record_ttfa(req_t0.elapsed().as_secs_f64());
                }
                let _ = tx.blocking_send(Ok(tail));
            }
            Ok(_) => {}
            Err(e) => {
                let _ = tx.blocking_send(Err(std::io::Error::other(e.to_string())));
            }
        }
    });

    Ok((
        StatusCode::OK,
        audio_headers(fmt, true),
        Body::from_stream(ReceiverStream::new(rx)),
    )
        .into_response())
}

/// Kokoro-FastAPI compatible `/dev/captioned_speech` endpoint:
/// - `stream: false` -> JSON `{ audio: "<base64>", audio_format: "audio/...", timestamps: [...] }`
/// - `stream: true`  -> NDJSON lines of `{ audio, audio_format, timestamps }\n` with cumulative offsets!
async fn handle_captioned_speech(
    State(state): State<Arc<AppState>>,
    Json(req): Json<SpeechRequest>,
) -> Result<Response, ApiError> {
    let req_t0 = Instant::now();
    let prep = prepare_speech(&state, req).await?;
    state
        .metrics
        .record_request("/dev/captioned_speech", prep.fmt, prep.stream);
    let in_flight = state.metrics.track_in_flight();
    let content_type = prep.fmt.content_type().to_string();

    if !prep.stream {
        let state_bg = Arc::clone(&state);
        let fmt = prep.fmt;
        let payload = tokio::task::spawn_blocking(move || -> Result<CaptionedSpeechResponse> {
            let _guard = in_flight;
            let mut all_pcm = Vec::new();
            let mut all_ts = Vec::new();
            synthesize_chunks(
                &state_bg,
                &prep,
                prep.return_timestamps,
                || false,
                |chunk| {
                    all_pcm.extend_from_slice(&chunk.pcm);
                    all_ts.extend(chunk.timestamps);
                    Ok(ControlFlow::Continue(()))
                },
            )?;
            let audio_bytes = encode_full(&all_pcm, fmt)?;
            Ok(CaptionedSpeechResponse {
                audio: BASE64.encode(&audio_bytes),
                audio_format: content_type,
                timestamps: all_ts,
            })
        })
        .await??;
        return Ok((StatusCode::OK, Json(payload)).into_response());
    }

    // Streaming NDJSON captioned speech (matches Kokoro-FastAPI JSONStreamingResponse)
    let (tx, rx) = mpsc::channel::<Result<Vec<u8>, std::io::Error>>(8);
    let state_bg = Arc::clone(&state);
    let fmt = prep.fmt;

    tokio::task::spawn_blocking(move || {
        let _guard = in_flight;
        let mut sent_first_audio = false;
        let res = synthesize_chunks(
            &state_bg,
            &prep,
            prep.return_timestamps,
            || tx.is_closed(),
            |chunk| {
                let bytes = match fmt {
                    AudioFormat::Wav if chunk.idx == 0 => {
                        let mut b = wav_header(None).to_vec();
                        b.extend_from_slice(&encode_pcm_bytes(&chunk.pcm));
                        b
                    }
                    AudioFormat::Wav | AudioFormat::Pcm => encode_pcm_bytes(&chunk.pcm),
                    AudioFormat::Mp3 | AudioFormat::Opus | AudioFormat::Aac | AudioFormat::Flac => {
                        encode_full(&chunk.pcm, fmt)?
                    }
                };
                let resp = CaptionedSpeechResponse {
                    audio: BASE64.encode(&bytes),
                    audio_format: content_type.clone(),
                    timestamps: chunk.timestamps,
                };
                let mut line = serde_json::to_vec(&resp)?;
                line.push(b'\n');
                if !sent_first_audio {
                    state_bg.metrics.record_ttfa(req_t0.elapsed().as_secs_f64());
                    sent_first_audio = true;
                }
                if tx.blocking_send(Ok(line)).is_err() {
                    return Ok(ControlFlow::Break(()));
                }
                Ok(ControlFlow::Continue(()))
            },
        );
        if let Err(e) = res {
            error!("captioned stream inference failed: {e:#}");
            let _ = tx.blocking_send(Err(std::io::Error::other(e.to_string())));
        }
    });

    Ok((
        StatusCode::OK,
        [
            (
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/json"),
            ),
            (header::CACHE_CONTROL, HeaderValue::from_static("no-cache")),
            (
                header::HeaderName::from_static("x-accel-buffering"),
                HeaderValue::from_static("no"),
            ),
        ],
        Body::from_stream(ReceiverStream::new(rx)),
    )
        .into_response())
}

async fn handle_phonemize(
    State(state): State<Arc<AppState>>,
    Json(req): Json<PhonemizeRequest>,
) -> Result<Json<PhonemizeResponse>, ApiError> {
    if req.text.trim().is_empty() {
        return Err(ApiError::bad_request("empty_text", "Text cannot be empty"));
    }
    let british = is_british(Some(&req.language), "");
    let config = Arc::clone(&state.config);
    let text = req.text;
    let resp = tokio::task::spawn_blocking(move || -> Result<PhonemizeResponse, ApiError> {
        let chunks = chunk_english_text(&text, british, &NormalizationOptions::default());
        let phonemes = chunks
            .iter()
            .map(|c| c.phonemes.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let mut tokens = Vec::new();
        for c in &chunks {
            let chunk_ids = config
                .encode_phonemes(&c.phonemes)
                .map_err(|e| ApiError::bad_request("phonemize_error", e.to_string()))?;
            tokens.extend(chunk_ids);
        }
        Ok(PhonemizeResponse { phonemes, tokens })
    })
    .await??;
    Ok(Json(resp))
}

async fn handle_generate_from_phonemes(
    State(state): State<Arc<AppState>>,
    Json(req): Json<GenerateFromPhonemesRequest>,
) -> Result<Response, ApiError> {
    if req.phonemes.trim().is_empty() {
        return Err(ApiError::bad_request(
            "empty_phonemes",
            "Phonemes cannot be empty",
        ));
    }
    validate_speed(req.speed)?;
    let permit = Arc::clone(&state.permits)
        .try_acquire_owned()
        .map_err(|_| ApiError::busy())?;
    state
        .metrics
        .record_request("/dev/generate_from_phonemes", AudioFormat::Wav, false);
    let in_flight = state.metrics.track_in_flight();

    let voice_expr = req.voice.unwrap_or_else(|| state.default_voice.clone());
    let state_bg = Arc::clone(&state);
    let speed = req.speed;
    let ps = req.phonemes;

    let bytes = tokio::task::spawn_blocking(move || -> Result<Vec<u8>, ApiError> {
        let (_guard, _permit) = (in_flight, permit);
        let (_, pack) = state_bg
            .voices
            .get(&voice_expr)
            .map_err(|e| ApiError::bad_request("invalid_voice", e.to_string()))?;
        let ref_s = pack.style_for_len(ps.chars().count());
        let wait_t0 = Instant::now();
        let mut eng = state_bg.engine.lock();
        let wait_s = wait_t0.elapsed().as_secs_f64();
        let infer_t0 = Instant::now();
        let out = eng.forward_phonemes(&ps, ref_s, speed, false, false)?;
        let infer_s = infer_t0.elapsed().as_secs_f64();
        drop(eng);
        state_bg
            .metrics
            .record_chunk(wait_s, infer_s, out.audio.len());
        let pcm = f32_to_i16(&out.audio, 1.0);
        Ok(encode_full(&pcm, AudioFormat::Wav)?)
    })
    .await??;

    Ok((
        StatusCode::OK,
        [(header::CONTENT_TYPE, HeaderValue::from_static("audio/wav"))],
        bytes,
    )
        .into_response())
}

async fn handle_voices(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    Json(serde_json::json!({ "voices": state.voices.list_voices() }))
}

async fn handle_models() -> Json<serde_json::Value> {
    let models = ["kokoro", "tts-1", "tts-1-hd", "gpt-4o-mini-tts"]
        .into_iter()
        .map(|id| {
            serde_json::json!({
                "id": id,
                "object": "model",
                "created": 1735689600,
                "owned_by": "hexgrad"
            })
        })
        .collect::<Vec<_>>();
    Json(serde_json::json!({ "object": "list", "data": models }))
}

async fn handle_health(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "status": "ok",
        "model": "hexgrad/Kokoro-82M",
        "arch": state.arch,
        "quant": state.quant,
        "sample_rate": SAMPLE_RATE,
    }))
}

async fn handle_metrics(State(state): State<Arc<AppState>>) -> Response {
    (
        StatusCode::OK,
        [(
            header::CONTENT_TYPE,
            HeaderValue::from_static(OPENMETRICS_CONTENT_TYPE),
        )],
        state.metrics.render(),
    )
        .into_response()
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => info!("Received SIGINT, shutting down gracefully"),
        _ = terminate => info!("Received SIGTERM, shutting down gracefully"),
    }
}

pub async fn serve(state: Arc<AppState>, host: &str, port: u16) -> Result<()> {
    let metadata_routes = Router::new()
        .route("/dev/phonemize", post(handle_phonemize))
        .route("/v1/audio/voices", get(handle_voices))
        .route("/v1/models", get(handle_models))
        .route("/health", get(handle_health))
        .route("/metrics", get(handle_metrics))
        .layer(TimeoutLayer::with_status_code(
            StatusCode::REQUEST_TIMEOUT,
            METADATA_ROUTE_TIMEOUT,
        ));

    let app = Router::new()
        .route("/v1/audio/speech", post(handle_speech))
        .route("/audio/speech", post(handle_speech))
        .route("/dev/captioned_speech", post(handle_captioned_speech))
        .route("/v1/audio/captioned_speech", post(handle_captioned_speech))
        .route(
            "/dev/generate_from_phonemes",
            post(handle_generate_from_phonemes),
        )
        .merge(metadata_routes)
        .layer(CatchPanicLayer::new())
        .layer(RequestBodyLimitLayer::new(MAX_REQUEST_BODY_BYTES))
        .layer(TraceLayer::new_for_http())
        .layer(PropagateRequestIdLayer::x_request_id())
        .layer(SetRequestIdLayer::x_request_id(MakeRequestUuid))
        .with_state(state);

    let listener = tokio::net::TcpListener::bind((host, port)).await?;
    let addr = listener.local_addr()?;
    info!("murmur listening on http://{addr}");
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}
