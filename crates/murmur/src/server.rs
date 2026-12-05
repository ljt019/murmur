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
use crate::config::SAMPLE_RATE;
use crate::engine::KokoroEngine;
use crate::g2p::{NormalizationOptions, WordTimestamp, chunk_english_text, join_timestamps};
use crate::voices::{VoiceManager, VoicePack, is_supported_model_name};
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
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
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
        let requests = Family::<RequestLabels, Counter>::default();
        let chunks = Counter::default();
        let audio_seconds = Counter::<f64, AtomicU64>::default();
        let inference_seconds = Counter::<f64, AtomicU64>::default();
        let in_flight = Gauge::default();
        let latency_buckets = [
            0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0,
        ];
        let rtf_buckets = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0];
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
            "Latency from request arrival to first encoded audio chunk",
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
    pub voices: VoiceManager,
    pub default_voice: String,
    pub metrics: ServerMetrics,
}

#[derive(Debug, Deserialize)]
pub struct SpeechRequest {
    #[serde(default = "default_model")]
    pub model: String,
    pub input: String,
    #[serde(default)]
    pub voice: Option<String>,
    #[serde(default = "default_format")]
    pub response_format: String,
    #[serde(default = "default_speed")]
    pub speed: f32,
    #[serde(default = "default_true")]
    pub stream: bool,
    #[serde(default)]
    pub lang_code: Option<String>,
    #[serde(default = "default_volume")]
    pub volume_multiplier: f32,
    #[serde(default)]
    pub normalization_options: NormalizationOptions,
    #[serde(default = "default_true")]
    pub return_timestamps: bool,
}

fn default_model() -> String {
    "kokoro".to_string()
}
fn default_format() -> String {
    "mp3".to_string()
}
fn default_speed() -> f32 {
    1.0
}
fn default_volume() -> f32 {
    1.0
}
fn default_true() -> bool {
    true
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

fn err_response(status: StatusCode, code: &str, msg: impl Into<String>) -> Response {
    let body = serde_json::json!({
        "error": {
            "code": code,
            "message": msg.into(),
            "type": "invalid_request_error",
        }
    });
    (status, Json(body)).into_response()
}

/// Validates request parameters and resolves the voice pack on a blocking thread so uncached
/// voice downloads never block a Tokio async worker thread.
async fn validate_speech_request(
    state: &Arc<AppState>,
    req: &SpeechRequest,
) -> Result<(VoicePack, AudioFormat, bool), Response> {
    if !is_supported_model_name(&req.model) {
        return Err(err_response(
            StatusCode::BAD_REQUEST,
            "invalid_model",
            format!("Unsupported model: {}", req.model),
        ));
    }
    if req.input.trim().is_empty() {
        return Err(err_response(
            StatusCode::BAD_REQUEST,
            "empty_input",
            "Input text cannot be empty",
        ));
    }
    if !(0.25..=4.0).contains(&req.speed) {
        return Err(err_response(
            StatusCode::BAD_REQUEST,
            "invalid_speed",
            format!("speed must be in [0.25, 4.0], got {}", req.speed),
        ));
    }
    if !(0.0..=10.0).contains(&req.volume_multiplier) {
        return Err(err_response(
            StatusCode::BAD_REQUEST,
            "invalid_volume",
            format!(
                "volume_multiplier must be in [0.0, 10.0], got {}",
                req.volume_multiplier
            ),
        ));
    }
    let fmt = AudioFormat::parse(&req.response_format)
        .map_err(|e| err_response(StatusCode::BAD_REQUEST, "invalid_format", e.to_string()))?;
    let voice_expr = req
        .voice
        .clone()
        .unwrap_or_else(|| state.default_voice.clone());
    let state_bg = Arc::clone(state);
    let (resolved_name, pack) =
        tokio::task::spawn_blocking(move || state_bg.voices.get(&voice_expr))
            .await
            .map_err(|e| {
                err_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "join_error",
                    e.to_string(),
                )
            })?
            .map_err(|e| err_response(StatusCode::BAD_REQUEST, "invalid_voice", e.to_string()))?;
    let lang = req
        .lang_code
        .as_deref()
        .and_then(|s| s.chars().next())
        .map(|c| c.to_ascii_lowercase())
        .unwrap_or_else(|| VoiceManager::default_lang_code(&resolved_name));
    let british = lang == 'b';
    Ok((pack, fmt, british))
}

async fn handle_speech(
    State(state): State<Arc<AppState>>,
    Json(req): Json<SpeechRequest>,
) -> Response {
    let req_t0 = Instant::now();
    let (pack, fmt, british) = match validate_speech_request(&state, &req).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    state
        .metrics
        .record_request("/v1/audio/speech", fmt, req.stream);

    let chunks = chunk_english_text(&req.input, british, &req.normalization_options);
    if chunks.is_empty() {
        return err_response(
            StatusCode::BAD_REQUEST,
            "no_speakable_text",
            "Input produced no speakable phonemes",
        );
    }

    let in_flight = state.metrics.track_in_flight();

    if !req.stream {
        let state_bg = Arc::clone(&state);
        let speed = req.speed;
        let vol = req.volume_multiplier;
        let res = tokio::task::spawn_blocking(move || -> Result<Vec<u8>> {
            let _guard = in_flight;
            let mut all_pcm: Vec<i16> = Vec::new();
            let total = chunks.len();
            for (idx, chunk) in chunks.into_iter().enumerate() {
                let ref_s = pack.style_for_len(chunk.phonemes.chars().count());
                let wait_t0 = Instant::now();
                let mut eng = state_bg.engine.lock();
                let wait_s = wait_t0.elapsed().as_secs_f64();
                let infer_t0 = Instant::now();
                let out = eng.forward_phonemes(&chunk.phonemes, ref_s, speed, false, false)?;
                let infer_s = infer_t0.elapsed().as_secs_f64();
                drop(eng);
                state_bg
                    .metrics
                    .record_chunk(wait_s, infer_s, out.audio.len());

                let pcm = f32_to_i16(&out.audio, vol);
                let mut empty_ts = Vec::new();
                let trimmed = trim_silence_and_adjust_timestamps(
                    &pcm,
                    &chunk.graphemes,
                    speed,
                    idx + 1 == total,
                    &mut empty_ts,
                );
                all_pcm.extend_from_slice(&trimmed);
            }
            let bytes = encode_full(&all_pcm, fmt)?;
            state_bg.metrics.record_ttfa(req_t0.elapsed().as_secs_f64());
            Ok(bytes)
        })
        .await;

        return match res {
            Ok(Ok(bytes)) => {
                let mut headers = HeaderMap::new();
                headers.insert(
                    header::CONTENT_TYPE,
                    HeaderValue::from_static(fmt.content_type()),
                );
                headers.insert(
                    header::CONTENT_DISPOSITION,
                    HeaderValue::from_str(&format!(
                        "attachment; filename=speech.{}",
                        fmt.extension()
                    ))
                    .unwrap(),
                );
                headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
                (StatusCode::OK, headers, bytes).into_response()
            }
            Ok(Err(e)) => {
                error!("speech generation failed: {e:#}");
                err_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "inference_error",
                    e.to_string(),
                )
            }
            Err(e) => err_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "join_error",
                e.to_string(),
            ),
        };
    }

    // Streaming audio response
    let (tx, rx) = mpsc::channel::<Result<Vec<u8>, std::io::Error>>(8);
    let state_bg = Arc::clone(&state);
    let speed = req.speed;
    let vol = req.volume_multiplier;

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
        let total = chunks.len();
        for (idx, chunk) in chunks.into_iter().enumerate() {
            if tx.is_closed() {
                return;
            }
            let ref_s = pack.style_for_len(chunk.phonemes.chars().count());
            let wait_t0 = Instant::now();
            let mut eng = state_bg.engine.lock();
            let wait_s = wait_t0.elapsed().as_secs_f64();
            if tx.is_closed() {
                return;
            }
            let infer_t0 = Instant::now();
            let out = match eng.forward_phonemes(&chunk.phonemes, ref_s, speed, false, false) {
                Ok(o) => o,
                Err(e) => {
                    error!("stream inference failed: {e:#}");
                    let _ = tx.blocking_send(Err(std::io::Error::other(e.to_string())));
                    return;
                }
            };
            let infer_s = infer_t0.elapsed().as_secs_f64();
            drop(eng);
            state_bg
                .metrics
                .record_chunk(wait_s, infer_s, out.audio.len());

            let pcm = f32_to_i16(&out.audio, vol);
            let mut empty_ts = Vec::new();
            let trimmed = trim_silence_and_adjust_timestamps(
                &pcm,
                &chunk.graphemes,
                speed,
                idx + 1 == total,
                &mut empty_ts,
            );
            match enc.push(&trimmed) {
                Ok(bytes) if !bytes.is_empty() => {
                    if !sent_first_audio {
                        state_bg.metrics.record_ttfa(req_t0.elapsed().as_secs_f64());
                        sent_first_audio = true;
                    }
                    if tx.blocking_send(Ok(bytes)).is_err() {
                        return;
                    }
                }
                Ok(_) => {}
                Err(e) => {
                    let _ = tx.blocking_send(Err(std::io::Error::other(e.to_string())));
                    return;
                }
            }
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

    let stream = ReceiverStream::new(rx);
    let mut headers = HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static(fmt.content_type()),
    );
    headers.insert(
        header::CONTENT_DISPOSITION,
        HeaderValue::from_str(&format!("attachment; filename=speech.{}", fmt.extension())).unwrap(),
    );
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    headers.insert("x-accel-buffering", HeaderValue::from_static("no"));
    (StatusCode::OK, headers, Body::from_stream(stream)).into_response()
}

/// Kokoro-FastAPI compatible `/dev/captioned_speech` endpoint:
/// - `stream: false` -> JSON `{ audio: "<base64>", audio_format: "audio/...", timestamps: [...] }`
/// - `stream: true`  -> NDJSON lines of `{ audio, audio_format, timestamps }\n` with cumulative offsets!
async fn handle_captioned_speech(
    State(state): State<Arc<AppState>>,
    Json(req): Json<SpeechRequest>,
) -> Response {
    let req_t0 = Instant::now();
    let (pack, fmt, british) = match validate_speech_request(&state, &req).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    state
        .metrics
        .record_request("/dev/captioned_speech", fmt, req.stream);

    let chunks = chunk_english_text(&req.input, british, &req.normalization_options);
    if chunks.is_empty() {
        return err_response(
            StatusCode::BAD_REQUEST,
            "no_speakable_text",
            "Input produced no speakable phonemes",
        );
    }

    let content_type = fmt.content_type().to_string();
    let return_ts = req.return_timestamps;
    let speed = req.speed;
    let vol = req.volume_multiplier;
    let in_flight = state.metrics.track_in_flight();

    if !req.stream {
        let state_bg = Arc::clone(&state);
        let res = tokio::task::spawn_blocking(move || -> Result<CaptionedSpeechResponse> {
            let _guard = in_flight;
            let mut all_pcm: Vec<i16> = Vec::new();
            let mut all_ts: Vec<WordTimestamp> = Vec::new();
            let mut offset_s = 0.0f64;
            let total = chunks.len();

            for (idx, mut chunk) in chunks.into_iter().enumerate() {
                let ref_s = pack.style_for_len(chunk.phonemes.chars().count());
                let wait_t0 = Instant::now();
                let mut eng = state_bg.engine.lock();
                let wait_s = wait_t0.elapsed().as_secs_f64();
                let infer_t0 = Instant::now();
                let out = eng.forward_phonemes(&chunk.phonemes, ref_s, speed, false, false)?;
                let infer_s = infer_t0.elapsed().as_secs_f64();
                drop(eng);
                state_bg
                    .metrics
                    .record_chunk(wait_s, infer_s, out.audio.len());

                let mut chunk_ts = if return_ts {
                    join_timestamps(&mut chunk.tokens, &out.pred_dur)
                } else {
                    Vec::new()
                };
                let pcm = f32_to_i16(&out.audio, vol);
                let trimmed = trim_silence_and_adjust_timestamps(
                    &pcm,
                    &chunk.graphemes,
                    speed,
                    idx + 1 == total,
                    &mut chunk_ts,
                );
                for ts in &mut chunk_ts {
                    ts.start_time = ((ts.start_time + offset_s) * 1000.0).round() / 1000.0;
                    ts.end_time = ((ts.end_time + offset_s) * 1000.0).round() / 1000.0;
                }
                offset_s += trimmed.len() as f64 / SAMPLE_RATE as f64;
                all_pcm.extend_from_slice(&trimmed);
                all_ts.extend(chunk_ts);
            }
            let audio_bytes = encode_full(&all_pcm, fmt)?;
            state_bg.metrics.record_ttfa(req_t0.elapsed().as_secs_f64());
            Ok(CaptionedSpeechResponse {
                audio: BASE64.encode(&audio_bytes),
                audio_format: content_type,
                timestamps: all_ts,
            })
        })
        .await;

        return match res {
            Ok(Ok(payload)) => (StatusCode::OK, Json(payload)).into_response(),
            Ok(Err(e)) => err_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "inference_error",
                e.to_string(),
            ),
            Err(e) => err_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "join_error",
                e.to_string(),
            ),
        };
    }

    // Streaming NDJSON captioned speech (matches Kokoro-FastAPI JSONStreamingResponse)
    let (tx, rx) = mpsc::channel::<Result<Vec<u8>, std::io::Error>>(8);
    let state_bg = Arc::clone(&state);

    tokio::task::spawn_blocking(move || {
        let _guard = in_flight;
        let mut offset_s = 0.0f64;
        let mut sent_first_audio = false;
        let total = chunks.len();
        for (idx, mut chunk) in chunks.into_iter().enumerate() {
            if tx.is_closed() {
                return;
            }
            let ref_s = pack.style_for_len(chunk.phonemes.chars().count());
            let wait_t0 = Instant::now();
            let mut eng = state_bg.engine.lock();
            let wait_s = wait_t0.elapsed().as_secs_f64();
            if tx.is_closed() {
                return;
            }
            let infer_t0 = Instant::now();
            let out = match eng.forward_phonemes(&chunk.phonemes, ref_s, speed, false, false) {
                Ok(o) => o,
                Err(e) => {
                    let _ = tx.blocking_send(Err(std::io::Error::other(e.to_string())));
                    return;
                }
            };
            let infer_s = infer_t0.elapsed().as_secs_f64();
            drop(eng);
            state_bg
                .metrics
                .record_chunk(wait_s, infer_s, out.audio.len());

            let mut chunk_ts = if return_ts {
                join_timestamps(&mut chunk.tokens, &out.pred_dur)
            } else {
                Vec::new()
            };
            let pcm = f32_to_i16(&out.audio, vol);
            let trimmed = trim_silence_and_adjust_timestamps(
                &pcm,
                &chunk.graphemes,
                speed,
                idx + 1 == total,
                &mut chunk_ts,
            );
            for ts in &mut chunk_ts {
                ts.start_time = ((ts.start_time + offset_s) * 1000.0).round() / 1000.0;
                ts.end_time = ((ts.end_time + offset_s) * 1000.0).round() / 1000.0;
            }
            offset_s += trimmed.len() as f64 / SAMPLE_RATE as f64;

            let audio_bytes = match fmt {
                AudioFormat::Wav if idx == 0 => {
                    let mut b = wav_header(None).to_vec();
                    b.extend_from_slice(&encode_pcm_bytes(&trimmed));
                    Ok(b)
                }
                AudioFormat::Wav | AudioFormat::Pcm => Ok(encode_pcm_bytes(&trimmed)),
                AudioFormat::Mp3 | AudioFormat::Opus | AudioFormat::Aac | AudioFormat::Flac => {
                    encode_full(&trimmed, fmt)
                }
            };
            match audio_bytes {
                Ok(bytes) => {
                    let resp = CaptionedSpeechResponse {
                        audio: BASE64.encode(&bytes),
                        audio_format: content_type.clone(),
                        timestamps: chunk_ts,
                    };
                    if let Ok(mut line) = serde_json::to_vec(&resp) {
                        line.push(b'\n');
                        if !sent_first_audio {
                            state_bg.metrics.record_ttfa(req_t0.elapsed().as_secs_f64());
                            sent_first_audio = true;
                        }
                        if tx.blocking_send(Ok(line)).is_err() {
                            return;
                        }
                    }
                }
                Err(e) => {
                    let _ = tx.blocking_send(Err(std::io::Error::other(e.to_string())));
                    return;
                }
            }
        }
    });

    let stream = ReceiverStream::new(rx);
    let mut headers = HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    headers.insert("x-accel-buffering", HeaderValue::from_static("no"));
    (StatusCode::OK, headers, Body::from_stream(stream)).into_response()
}

async fn handle_phonemize(
    State(state): State<Arc<AppState>>,
    Json(req): Json<PhonemizeRequest>,
) -> Response {
    if req.text.trim().is_empty() {
        return err_response(
            StatusCode::BAD_REQUEST,
            "empty_text",
            "Text cannot be empty",
        );
    }
    let british = req.language.to_ascii_lowercase().starts_with('b')
        || req.language.eq_ignore_ascii_case("en-gb");
    let chunks = chunk_english_text(&req.text, british, &NormalizationOptions::default());
    let phonemes = chunks
        .iter()
        .map(|c| c.phonemes.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    let tokens = {
        let eng = state.engine.lock();
        eng.config.encode_phonemes(&phonemes).unwrap_or_default()
    };
    Json(PhonemizeResponse { phonemes, tokens }).into_response()
}

async fn handle_generate_from_phonemes(
    State(state): State<Arc<AppState>>,
    Json(req): Json<GenerateFromPhonemesRequest>,
) -> Response {
    if req.phonemes.trim().is_empty() {
        return err_response(
            StatusCode::BAD_REQUEST,
            "empty_phonemes",
            "Phonemes cannot be empty",
        );
    }
    let voice_expr = req.voice.unwrap_or_else(|| state.default_voice.clone());
    let state_bg = Arc::clone(&state);
    let speed = req.speed;
    let ps = req.phonemes;
    let res = tokio::task::spawn_blocking(move || -> Result<Vec<u8>> {
        let (_, pack) = state_bg.voices.get(&voice_expr)?;
        let ref_s = pack.style_for_len(ps.chars().count());
        let out = {
            let mut eng = state_bg.engine.lock();
            eng.forward_phonemes(&ps, ref_s, speed, false, false)?
        };
        let pcm = f32_to_i16(&out.audio, 1.0);
        encode_full(&pcm, AudioFormat::Wav)
    })
    .await;

    match res {
        Ok(Ok(bytes)) => {
            let mut headers = HeaderMap::new();
            headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("audio/wav"));
            (StatusCode::OK, headers, bytes).into_response()
        }
        Ok(Err(e)) => err_response(StatusCode::BAD_REQUEST, "generation_error", e.to_string()),
        Err(e) => err_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "join_error",
            e.to_string(),
        ),
    }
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
    let (arch, quant) = {
        let eng = state.engine.lock();
        (eng.gpu_info.arch.clone(), eng.quant_mode().name())
    };
    Json(serde_json::json!({
        "status": "ok",
        "model": "hexgrad/Kokoro-82M",
        "arch": arch,
        "quant": quant,
        "sample_rate": SAMPLE_RATE,
    }))
}

async fn handle_metrics(State(state): State<Arc<AppState>>) -> Response {
    let body = state.metrics.render();
    let mut headers = HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static(OPENMETRICS_CONTENT_TYPE),
    );
    (StatusCode::OK, headers, body).into_response()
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

    let addr: SocketAddr = format!("{host}:{port}").parse()?;
    info!("murmur listening on http://{addr}");
    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}
