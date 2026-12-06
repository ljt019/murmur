//! OpenAI-compatible HTTP server with streaming audio & word-level timestamp endpoints:
//! - `POST /v1/audio/speech` (OpenAI-compatible streaming & non-streaming TTS)
//! - `POST /dev/captioned_speech` (Kokoro-FastAPI compatible JSON & streaming NDJSON with word timestamps)
//! - `POST /dev/phonemize`
//! - `POST /dev/generate_from_phonemes`
//! - `GET  /v1/audio/voices`, `GET /v1/models`, `GET /health`, `GET /metrics`

use crate::audio::{
    AudioFormat, StreamingEncoder, encode_full, encode_pcm_bytes, f32_to_i16, postprocess_chunk,
    wav_header,
};
use crate::config::{KokoroConfig, SAMPLE_RATE};
use crate::engine::{KokoroEngine, SynthOutput, max_phonemes_for_speed};
use crate::g2p::{
    NormalizationOptions, PhonemeChunk, WordTimestamp, chunk_english_text,
    chunk_english_text_capped,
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
    registry::{Metric, Registry},
};
use serde::{Deserialize, Serialize};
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
        fn reg<M: Clone + Metric>(r: &mut Registry, name: &str, help: &str, m: M) -> M {
            r.register(name, help, m.clone());
            m
        }

        Self {
            requests: reg(
                &mut registry,
                "murmur_requests",
                "Total synthesis requests received",
                Family::default(),
            ),
            chunks: reg(
                &mut registry,
                "murmur_chunks",
                "Total text chunks synthesized",
                Counter::default(),
            ),
            audio_seconds: reg(
                &mut registry,
                "murmur_audio_seconds",
                "Total seconds of audio generated",
                Counter::default(),
            ),
            inference_seconds: reg(
                &mut registry,
                "murmur_inference_seconds",
                "Total GPU inference seconds",
                Counter::default(),
            ),
            in_flight: reg(
                &mut registry,
                "murmur_in_flight_requests",
                "Currently active synthesis requests",
                Gauge::default(),
            ),
            chunk_inference_seconds: reg(
                &mut registry,
                "murmur_chunk_inference_duration_seconds",
                "Per-chunk GPU inference latency in seconds",
                Histogram::new(latency_buckets),
            ),
            chunk_rtf: reg(
                &mut registry,
                "murmur_chunk_rtf",
                "Per-chunk real-time factor (inference_s / audio_s)",
                Histogram::new(rtf_buckets),
            ),
            queue_wait_seconds: reg(
                &mut registry,
                "murmur_engine_queue_wait_seconds",
                "Time spent waiting to acquire the GPU engine lock",
                Histogram::new(latency_buckets),
            ),
            time_to_first_audio_seconds: reg(
                &mut registry,
                "murmur_time_to_first_audio_seconds",
                "Streaming latency from request arrival to first encoded audio chunk",
                Histogram::new(latency_buckets),
            ),
            registry,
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

    fn record_ttfa(&self, t0: &mut Option<Instant>) {
        if let Some(t) = t0.take() {
            self.time_to_first_audio_seconds
                .observe(t.elapsed().as_secs_f64());
        }
    }

    fn render(&self) -> String {
        let mut buf = String::new();
        let _ = encode_prometheus(&mut buf, &self.registry);
        buf
    }
}

pub struct AppState {
    pub engine: Mutex<KokoroEngine>,
    /// Immutable metadata copied out of `KokoroEngine` at startup so `/health` and
    /// `/dev/phonemize` never block Tokio async workers on the GPU mutex.
    pub config: Arc<KokoroConfig>,
    pub arch: String,
    pub quant: &'static str,
    pub max_frames: usize,
    pub voices: VoiceManager,
    pub default_voice: String,
    pub metrics: ServerMetrics,
    pub permits: Arc<Semaphore>,
}

impl AppState {
    pub fn new(engine: KokoroEngine, voices: VoiceManager, default_voice: String) -> Self {
        let config = Arc::new(engine.config.clone());
        let arch = engine.gpu_info.arch.clone();
        let quant = engine.weights.quant.name();
        let max_frames = engine.max_frames;
        Self {
            engine: Mutex::new(engine),
            config,
            arch,
            quant,
            max_frames,
            voices,
            default_voice,
            metrics: ServerMetrics::default(),
            permits: Arc::new(Semaphore::new(MAX_CONCURRENT_SYNTH)),
        }
    }
    fn infer_timed(
        &self,
        phonemes: &str,
        ref_s: &[f32],
        speed: f32,
        mut is_cancelled: impl FnMut() -> bool,
    ) -> Result<Option<SynthOutput>> {
        if is_cancelled() {
            return Ok(None);
        }
        let wait_t0 = Instant::now();
        let mut eng = self.engine.lock();
        let wait_s = wait_t0.elapsed().as_secs_f64();
        if is_cancelled() {
            return Ok(None);
        }
        let infer_t0 = Instant::now();
        let out = eng.forward_phonemes(phonemes, ref_s, speed, false, false)?;
        let infer_s = infer_t0.elapsed().as_secs_f64();
        drop(eng);
        self.metrics.record_chunk(wait_s, infer_s, out.audio.len());
        Ok(Some(out))
    }
}

struct ApiError {
    status: StatusCode,
    code: &'static str,
    message: String,
}

impl ApiError {
    fn new(status: StatusCode, code: &'static str, msg: impl Into<String>) -> Self {
        Self {
            status,
            code,
            message: msg.into(),
        }
    }

    fn bad_request(code: &'static str, msg: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, code, msg)
    }

    fn busy() -> Self {
        Self::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_busy",
            "Too many concurrent synthesis requests",
        )
    }
}

impl From<anyhow::Error> for ApiError {
    fn from(e: anyhow::Error) -> Self {
        error!("inference error: {e:#}");
        Self::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "inference_error",
            e.to_string(),
        )
    }
}

impl From<JoinError> for ApiError {
    fn from(e: JoinError) -> Self {
        error!("worker join error: {e}");
        Self::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "join_error",
            e.to_string(),
        )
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
    audio_format: &'static str,
    timestamps: Vec<WordTimestamp>,
}

#[derive(Debug, Deserialize)]
struct PhonemizeRequest {
    text: String,
    language: Option<String>,
}

#[derive(Debug, Deserialize)]
struct GenerateFromPhonemesRequest {
    phonemes: String,
    voice: Option<String>,
    speed: Option<f32>,
}

fn bad<T>(code: &'static str, msg: impl Into<String>) -> Result<T, ApiError> {
    Err(ApiError::bad_request(code, msg))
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
        return bad(
            "invalid_speed",
            format!("speed must be in [0.25, 4.0], got {speed}"),
        );
    }
    Ok(())
}

/// Validates request parameters, acquires a bounded synthesis permit, and runs both voice
/// resolution (potentially downloading from HF) and CPU/neural G2P on a blocking thread.
async fn prepare_speech(
    state: &Arc<AppState>,
    endpoint: &'static str,
    req: SpeechRequest,
) -> Result<PreparedSpeech, ApiError> {
    if !is_supported_model_name(&req.model) {
        return bad("invalid_model", format!("Unsupported model: {}", req.model));
    }
    if req.input.trim().is_empty() {
        return bad("empty_input", "Input text cannot be empty");
    }
    validate_speed(req.speed)?;
    if !(0.0..=10.0).contains(&req.volume_multiplier) {
        return bad(
            "invalid_volume",
            format!(
                "volume_multiplier must be in [0.0, 10.0], got {}",
                req.volume_multiplier
            ),
        );
    }
    let fmt = AudioFormat::parse(&req.response_format)
        .map_err(|e| ApiError::bad_request("invalid_format", e.to_string()))?;
    let permit = Arc::clone(&state.permits)
        .try_acquire_owned()
        .map_err(|_| ApiError::busy())?;

    let voice_expr = req.voice.unwrap_or_else(|| state.default_voice.clone());
    let state_bg = Arc::clone(state);

    let (pack, chunks) = tokio::task::spawn_blocking(
        move || -> Result<(VoicePack, Vec<PhonemeChunk>), ApiError> {
            let (resolved_name, pack) = state_bg
                .voices
                .get(&voice_expr)
                .map_err(|e| ApiError::bad_request("invalid_voice", e.to_string()))?;
            let british = is_british(req.lang_code.as_deref(), &resolved_name);
            let max_ph = max_phonemes_for_speed(state_bg.max_frames, req.speed);
            let chunks =
                chunk_english_text_capped(&req.input, british, &req.normalization_options, max_ph);
            if chunks.is_empty() {
                return bad("no_speakable_text", "Input produced no speakable phonemes");
            }
            Ok((pack, chunks))
        },
    )
    .await??;

    state.metrics.record_request(endpoint, fmt, req.stream);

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

/// Shared per-chunk GPU synthesis, metrics, silence trimming, and cumulative timestamp offset
/// pipeline used by all streaming and non-streaming endpoints.
fn synthesize_chunks(
    state: &AppState,
    prep: &PreparedSpeech,
    want_ts: bool,
    mut is_cancelled: impl FnMut() -> bool,
    mut on_chunk: impl FnMut(usize, Vec<i16>, Vec<WordTimestamp>) -> Result<()>,
) -> Result<()> {
    let total = prep.chunks.len();
    let mut offset_s = 0.0f64;

    for (idx, chunk) in prep.chunks.iter().enumerate() {
        let ref_s = prep.pack.style_for_len(chunk.phonemes.chars().count());
        let Some(out) = state.infer_timed(&chunk.phonemes, ref_s, prep.speed, &mut is_cancelled)?
        else {
            return Ok(());
        };
        let (pcm, timestamps) = postprocess_chunk(
            &out.audio,
            &out.pred_dur,
            chunk,
            prep.volume_multiplier,
            prep.speed,
            idx + 1 == total,
            want_ts,
            &mut offset_s,
        );
        on_chunk(idx, pcm, timestamps)?;
    }
    Ok(())
}

fn synthesize_all(
    state: &AppState,
    prep: &PreparedSpeech,
    want_ts: bool,
) -> Result<(Vec<i16>, Vec<WordTimestamp>)> {
    let (mut all_pcm, mut all_ts) = (Vec::new(), Vec::new());
    synthesize_chunks(
        state,
        prep,
        want_ts,
        || false,
        |_, pcm, ts| {
            all_pcm.extend_from_slice(&pcm);
            all_ts.extend(ts);
            Ok(())
        },
    )?;
    Ok((all_pcm, all_ts))
}

fn send_stream_err(tx: &mpsc::Sender<Result<Vec<u8>, std::io::Error>>, e: impl std::fmt::Display) {
    let _ = tx.blocking_send(Err(std::io::Error::other(e.to_string())));
}

fn stream_response(
    headers: HeaderMap,
    work: impl FnOnce(mpsc::Sender<Result<Vec<u8>, std::io::Error>>) + Send + 'static,
) -> Response {
    let (tx, rx) = mpsc::channel(8);
    tokio::task::spawn_blocking(move || work(tx));
    (headers, Body::from_stream(ReceiverStream::new(rx))).into_response()
}

fn response_headers(
    content_type: &'static str,
    filename_ext: Option<&str>,
    streaming: bool,
) -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    if let Some(ext) = filename_ext {
        headers.insert(
            header::CONTENT_DISPOSITION,
            HeaderValue::from_str(&format!("attachment; filename=speech.{ext}"))
                .expect("valid ASCII header"),
        );
    }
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
    let prep = prepare_speech(&state, "/v1/audio/speech", req).await?;
    let fmt = prep.fmt;
    let headers = response_headers(fmt.content_type(), Some(fmt.extension()), prep.stream);

    if !prep.stream {
        let bytes = tokio::task::spawn_blocking(move || -> Result<Vec<u8>> {
            let (all_pcm, _) = synthesize_all(&state, &prep, false)?;
            encode_full(&all_pcm, fmt)
        })
        .await??;
        return Ok((headers, bytes).into_response());
    }

    Ok(stream_response(headers, move |tx| {
        let Ok(mut enc) = StreamingEncoder::new(fmt).inspect_err(|e| send_stream_err(&tx, e))
        else {
            return;
        };
        let hdr = enc.header();
        if !hdr.is_empty() && tx.blocking_send(Ok(hdr)).is_err() {
            return;
        }
        let mut ttfa_t0 = Some(req_t0);
        let res = synthesize_chunks(
            &state,
            &prep,
            false,
            || tx.is_closed(),
            |_, pcm, _| {
                let bytes = enc.push(&pcm)?;
                if !bytes.is_empty() {
                    state.metrics.record_ttfa(&mut ttfa_t0);
                    let _ = tx.blocking_send(Ok(bytes));
                }
                Ok(())
            },
        );
        if let Err(e) = res {
            error!("stream inference failed: {e:#}");
            send_stream_err(&tx, e);
            return;
        }
        if tx.is_closed() {
            return;
        }
        match enc.finish() {
            Ok(tail) if !tail.is_empty() => {
                state.metrics.record_ttfa(&mut ttfa_t0);
                let _ = tx.blocking_send(Ok(tail));
            }
            Ok(_) => {}
            Err(e) => send_stream_err(&tx, e),
        }
    }))
}

/// Kokoro-FastAPI compatible `/dev/captioned_speech` endpoint:
/// - `stream: false` -> JSON `{ audio: "<base64>", audio_format: "audio/...", timestamps: [...] }`
/// - `stream: true`  -> NDJSON lines of `{ audio, audio_format, timestamps }\n` with cumulative offsets!
async fn handle_captioned_speech(
    State(state): State<Arc<AppState>>,
    Json(req): Json<SpeechRequest>,
) -> Result<Response, ApiError> {
    let req_t0 = Instant::now();
    let prep = prepare_speech(&state, "/dev/captioned_speech", req).await?;
    let fmt = prep.fmt;
    let audio_format = fmt.content_type();

    if !prep.stream {
        let payload = tokio::task::spawn_blocking(move || -> Result<CaptionedSpeechResponse> {
            let (all_pcm, all_ts) = synthesize_all(&state, &prep, prep.return_timestamps)?;
            let audio_bytes = encode_full(&all_pcm, fmt)?;
            Ok(CaptionedSpeechResponse {
                audio: BASE64.encode(&audio_bytes),
                audio_format,
                timestamps: all_ts,
            })
        })
        .await??;
        return Ok(Json(payload).into_response());
    }

    let headers = response_headers("application/json", None, true);
    Ok(stream_response(headers, move |tx| {
        let mut ttfa_t0 = Some(req_t0);
        let res = synthesize_chunks(
            &state,
            &prep,
            prep.return_timestamps,
            || tx.is_closed(),
            |idx, pcm, timestamps| {
                let bytes = match fmt {
                    AudioFormat::Wav if idx == 0 => {
                        [&wav_header(None)[..], &encode_pcm_bytes(&pcm)].concat()
                    }
                    AudioFormat::Wav | AudioFormat::Pcm => encode_pcm_bytes(&pcm),
                    AudioFormat::Mp3 | AudioFormat::Opus | AudioFormat::Aac | AudioFormat::Flac => {
                        encode_full(&pcm, fmt)?
                    }
                };
                let resp = CaptionedSpeechResponse {
                    audio: BASE64.encode(&bytes),
                    audio_format,
                    timestamps,
                };
                let mut line = serde_json::to_vec(&resp)?;
                line.push(b'\n');
                state.metrics.record_ttfa(&mut ttfa_t0);
                let _ = tx.blocking_send(Ok(line));
                Ok(())
            },
        );
        if let Err(e) = res {
            error!("captioned stream inference failed: {e:#}");
            send_stream_err(&tx, e);
        }
    }))
}

async fn handle_phonemize(
    State(state): State<Arc<AppState>>,
    Json(req): Json<PhonemizeRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    if req.text.trim().is_empty() {
        return bad("empty_text", "Text cannot be empty");
    }
    let british = is_british(req.language.as_deref(), "");
    let config = Arc::clone(&state.config);
    let resp = tokio::task::spawn_blocking(move || -> Result<serde_json::Value, ApiError> {
        let chunks = chunk_english_text(&req.text, british, &NormalizationOptions::default());
        let phonemes = chunks
            .iter()
            .map(|c| c.phonemes.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let tokens = chunks
            .iter()
            .map(|c| config.encode_phonemes(&c.phonemes))
            .collect::<Result<Vec<_>>>()
            .map_err(|e| ApiError::bad_request("phonemize_error", e.to_string()))?
            .concat();
        Ok(serde_json::json!({ "phonemes": phonemes, "tokens": tokens }))
    })
    .await??;
    Ok(Json(resp))
}

async fn handle_generate_from_phonemes(
    State(state): State<Arc<AppState>>,
    Json(req): Json<GenerateFromPhonemesRequest>,
) -> Result<Response, ApiError> {
    if req.phonemes.trim().is_empty() {
        return bad("empty_phonemes", "Phonemes cannot be empty");
    }
    let speed = req.speed.unwrap_or(1.0);
    validate_speed(speed)?;
    state
        .config
        .encode_phonemes(&req.phonemes)
        .map_err(|e| ApiError::bad_request("invalid_phonemes", e.to_string()))?;
    let permit = Arc::clone(&state.permits)
        .try_acquire_owned()
        .map_err(|_| ApiError::busy())?;
    state
        .metrics
        .record_request("/dev/generate_from_phonemes", AudioFormat::Wav, false);

    let voice_expr = req.voice.unwrap_or_else(|| state.default_voice.clone());
    let bytes = tokio::task::spawn_blocking(move || -> Result<Vec<u8>, ApiError> {
        let _permit = permit;
        let (_, pack) = state
            .voices
            .get(&voice_expr)
            .map_err(|e| ApiError::bad_request("invalid_voice", e.to_string()))?;
        let ref_s = pack.style_for_len(req.phonemes.chars().count());
        let out = state
            .infer_timed(&req.phonemes, ref_s, speed, || false)?
            .expect("non-cancellable inference");
        let pcm = f32_to_i16(&out.audio, 1.0);
        Ok(encode_full(&pcm, AudioFormat::Wav)?)
    })
    .await??;

    Ok(([(header::CONTENT_TYPE, "audio/wav")], bytes).into_response())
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
    state
        .metrics
        .in_flight
        .set((MAX_CONCURRENT_SYNTH - state.permits.available_permits()) as i64);
    (
        [(header::CONTENT_TYPE, OPENMETRICS_CONTENT_TYPE)],
        state.metrics.render(),
    )
        .into_response()
}

async fn shutdown_signal() {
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
        _ = tokio::signal::ctrl_c() => info!("Received SIGINT, shutting down gracefully"),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_request_bounds_headers_and_errors() {
        for ok in [0.25, 1.0, 4.0] {
            assert!(validate_speed(ok).is_ok());
        }
        for bad in [0.0, -1.0, 0.24, 4.01, f32::NAN, f32::INFINITY] {
            assert!(validate_speed(bad).is_err());
        }
        let req: SpeechRequest = serde_json::from_str(r#"{"input":"hi"}"#).unwrap();
        assert_eq!(req.model, "kokoro");
        assert_eq!(req.response_format, "mp3");
        assert_eq!(req.speed, 1.0);
        assert!(req.stream);

        let hdrs = response_headers("audio/mpeg", Some("mp3"), true);
        assert_eq!(hdrs[header::CONTENT_TYPE], "audio/mpeg");
        assert_eq!(hdrs["x-accel-buffering"], "no");
        assert_eq!(
            hdrs[header::CONTENT_DISPOSITION],
            "attachment; filename=speech.mp3"
        );

        assert_eq!(
            ApiError::bad_request("bad", "x").into_response().status(),
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            ApiError::busy().into_response().status(),
            StatusCode::SERVICE_UNAVAILABLE
        );
        let m = ServerMetrics::default();
        m.record_request("/v1/audio/speech", AudioFormat::Opus, true);
        assert!(m.render().contains("murmur_requests_total"));
    }
}
