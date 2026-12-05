//! OpenAI-compatible HTTP server with streaming audio & word-level timestamp endpoints:
//! - `POST /v1/audio/speech` (OpenAI-compatible streaming & non-streaming TTS)
//! - `POST /dev/captioned_speech` (Kokoro-FastAPI compatible JSON & streaming NDJSON with word timestamps)
//! - `POST /dev/phonemize`
//! - `POST /dev/generate_from_phonemes`
//! - `GET  /v1/audio/voices`, `GET /v1/models`, `GET /health`, `GET /metrics`

use crate::audio::{
    AudioFormat, StreamingMp3Encoder, encode_flac, encode_full, encode_pcm_bytes, f32_to_i16,
    trim_silence_and_adjust_timestamps, wav_header,
};
use crate::config::SAMPLE_RATE;
use crate::engine::KokoroEngine;
use crate::g2p::{NormalizationOptions, WordTimestamp, chunk_english_text, join_timestamps};
use crate::voices::{VoiceManager, is_supported_model_name};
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
use serde::{Deserialize, Serialize};
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tracing::{error, info};

pub struct ServerMetrics {
    pub requests_total: AtomicU64,
    pub chunks_total: AtomicU64,
    pub audio_samples_total: AtomicU64,
    pub inference_us_total: AtomicU64,
}

impl Default for ServerMetrics {
    fn default() -> Self {
        Self {
            requests_total: AtomicU64::new(0),
            chunks_total: AtomicU64::new(0),
            audio_samples_total: AtomicU64::new(0),
            inference_us_total: AtomicU64::new(0),
        }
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

fn validate_speech_request(
    state: &AppState,
    req: &SpeechRequest,
) -> Result<(String, AudioFormat, bool), Response> {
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
    // Validate voice upfront before streaming headers are sent
    let (resolved_name, _) = state
        .voices
        .get(&voice_expr)
        .map_err(|e| err_response(StatusCode::BAD_REQUEST, "invalid_voice", e.to_string()))?;
    let lang = req
        .lang_code
        .as_deref()
        .and_then(|s| s.chars().next())
        .map(|c| c.to_ascii_lowercase())
        .unwrap_or_else(|| VoiceManager::default_lang_code(&resolved_name));
    let british = lang == 'b';
    Ok((voice_expr, fmt, british))
}

async fn handle_speech(
    State(state): State<Arc<AppState>>,
    Json(req): Json<SpeechRequest>,
) -> Response {
    let (voice_expr, fmt, british) = match validate_speech_request(&state, &req) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    state.metrics.requests_total.fetch_add(1, Ordering::Relaxed);

    let chunks = chunk_english_text(&req.input, british, &req.normalization_options);
    if chunks.is_empty() {
        return err_response(
            StatusCode::BAD_REQUEST,
            "no_speakable_text",
            "Input produced no speakable phonemes",
        );
    }

    if !req.stream {
        let state_bg = Arc::clone(&state);
        let speed = req.speed;
        let vol = req.volume_multiplier;
        let res = tokio::task::spawn_blocking(move || -> Result<Vec<u8>> {
            let (_, pack) = state_bg.voices.get(&voice_expr)?;
            let mut all_pcm: Vec<i16> = Vec::new();
            let total = chunks.len();
            for (idx, chunk) in chunks.into_iter().enumerate() {
                let t0 = Instant::now();
                let ref_s = pack.style_for_len(chunk.phonemes.chars().count());
                let out = {
                    let mut eng = state_bg.engine.lock();
                    eng.forward_phonemes(&chunk.phonemes, ref_s, speed, false, false)?
                };
                state_bg
                    .metrics
                    .inference_us_total
                    .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                state_bg
                    .metrics
                    .chunks_total
                    .fetch_add(1, Ordering::Relaxed);
                state_bg
                    .metrics
                    .audio_samples_total
                    .fetch_add(out.audio.len() as u64, Ordering::Relaxed);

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
            encode_full(&all_pcm, fmt)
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
        let Ok((_, pack)) = state_bg.voices.get(&voice_expr) else {
            return;
        };
        if fmt == AudioFormat::Wav && tx.blocking_send(Ok(wav_header(None).to_vec())).is_err() {
            return;
        }
        let mut mp3_enc = (fmt == AudioFormat::Mp3).then(StreamingMp3Encoder::new);
        let mut flac_pcm: Vec<i16> = Vec::new();
        let total = chunks.len();
        for (idx, chunk) in chunks.into_iter().enumerate() {
            let t0 = Instant::now();
            let ref_s = pack.style_for_len(chunk.phonemes.chars().count());
            let out = {
                let mut eng = state_bg.engine.lock();
                match eng.forward_phonemes(&chunk.phonemes, ref_s, speed, false, false) {
                    Ok(o) => o,
                    Err(e) => {
                        error!("stream inference failed: {e:#}");
                        let _ = tx.blocking_send(Err(std::io::Error::other(e.to_string())));
                        return;
                    }
                }
            };
            state_bg
                .metrics
                .inference_us_total
                .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
            state_bg
                .metrics
                .chunks_total
                .fetch_add(1, Ordering::Relaxed);
            state_bg
                .metrics
                .audio_samples_total
                .fetch_add(out.audio.len() as u64, Ordering::Relaxed);

            let pcm = f32_to_i16(&out.audio, vol);
            let mut empty_ts = Vec::new();
            let trimmed = trim_silence_and_adjust_timestamps(
                &pcm,
                &chunk.graphemes,
                speed,
                idx + 1 == total,
                &mut empty_ts,
            );
            let encoded = match fmt {
                AudioFormat::Wav | AudioFormat::Pcm => Ok(encode_pcm_bytes(&trimmed)),
                AudioFormat::Mp3 => mp3_enc.as_mut().unwrap().push(&trimmed),
                AudioFormat::Flac => {
                    flac_pcm.extend_from_slice(&trimmed);
                    Ok(Vec::new())
                }
            };
            match encoded {
                Ok(bytes) if !bytes.is_empty() => {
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
        if let Some(mut enc) = mp3_enc {
            match enc.finish() {
                Ok(tail) if !tail.is_empty() => {
                    let _ = tx.blocking_send(Ok(tail));
                }
                Ok(_) => {}
                Err(e) => {
                    let _ = tx.blocking_send(Err(std::io::Error::other(e.to_string())));
                }
            }
        } else if fmt == AudioFormat::Flac && !flac_pcm.is_empty() {
            match encode_flac(&flac_pcm) {
                Ok(bytes) => {
                    let _ = tx.blocking_send(Ok(bytes));
                }
                Err(e) => {
                    let _ = tx.blocking_send(Err(std::io::Error::other(e.to_string())));
                }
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
    let (voice_expr, fmt, british) = match validate_speech_request(&state, &req) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    state.metrics.requests_total.fetch_add(1, Ordering::Relaxed);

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

    if !req.stream {
        let state_bg = Arc::clone(&state);
        let res = tokio::task::spawn_blocking(move || -> Result<CaptionedSpeechResponse> {
            let (_, pack) = state_bg.voices.get(&voice_expr)?;
            let mut all_pcm: Vec<i16> = Vec::new();
            let mut all_ts: Vec<WordTimestamp> = Vec::new();
            let mut offset_s = 0.0f64;
            let total = chunks.len();

            for (idx, mut chunk) in chunks.into_iter().enumerate() {
                let t0 = Instant::now();
                let ref_s = pack.style_for_len(chunk.phonemes.chars().count());
                let out = {
                    let mut eng = state_bg.engine.lock();
                    eng.forward_phonemes(&chunk.phonemes, ref_s, speed, false, false)?
                };
                state_bg
                    .metrics
                    .inference_us_total
                    .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                state_bg
                    .metrics
                    .chunks_total
                    .fetch_add(1, Ordering::Relaxed);
                state_bg
                    .metrics
                    .audio_samples_total
                    .fetch_add(out.audio.len() as u64, Ordering::Relaxed);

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
        let Ok((_, pack)) = state_bg.voices.get(&voice_expr) else {
            return;
        };
        let mut offset_s = 0.0f64;
        let total = chunks.len();
        for (idx, mut chunk) in chunks.into_iter().enumerate() {
            let t0 = Instant::now();
            let ref_s = pack.style_for_len(chunk.phonemes.chars().count());
            let out = {
                let mut eng = state_bg.engine.lock();
                match eng.forward_phonemes(&chunk.phonemes, ref_s, speed, false, false) {
                    Ok(o) => o,
                    Err(e) => {
                        let _ = tx.blocking_send(Err(std::io::Error::other(e.to_string())));
                        return;
                    }
                }
            };
            state_bg
                .metrics
                .inference_us_total
                .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
            state_bg
                .metrics
                .chunks_total
                .fetch_add(1, Ordering::Relaxed);
            state_bg
                .metrics
                .audio_samples_total
                .fetch_add(out.audio.len() as u64, Ordering::Relaxed);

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
                AudioFormat::Mp3 | AudioFormat::Flac => encode_full(&trimmed, fmt),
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

async fn handle_metrics(State(state): State<Arc<AppState>>) -> String {
    let reqs = state.metrics.requests_total.load(Ordering::Relaxed);
    let chunks = state.metrics.chunks_total.load(Ordering::Relaxed);
    let samples = state.metrics.audio_samples_total.load(Ordering::Relaxed);
    let inf_us = state.metrics.inference_us_total.load(Ordering::Relaxed);
    let audio_s = samples as f64 / SAMPLE_RATE as f64;
    let inf_s = inf_us as f64 / 1e6;
    format!(
        "# TYPE murmur_requests_total counter\nmurmur_requests_total {reqs}\n\
         # TYPE murmur_chunks_total counter\nmurmur_chunks_total {chunks}\n\
         # TYPE murmur_audio_seconds_total counter\nmurmur_audio_seconds_total {audio_s:.6}\n\
         # TYPE murmur_inference_seconds_total counter\nmurmur_inference_seconds_total {inf_s:.6}\n"
    )
}

pub async fn serve(state: Arc<AppState>, host: &str, port: u16) -> Result<()> {
    let app = Router::new()
        .route("/v1/audio/speech", post(handle_speech))
        .route("/audio/speech", post(handle_speech))
        .route("/dev/captioned_speech", post(handle_captioned_speech))
        .route("/v1/audio/captioned_speech", post(handle_captioned_speech))
        .route("/dev/phonemize", post(handle_phonemize))
        .route(
            "/dev/generate_from_phonemes",
            post(handle_generate_from_phonemes),
        )
        .route("/v1/audio/voices", get(handle_voices))
        .route("/v1/models", get(handle_models))
        .route("/health", get(handle_health))
        .route("/metrics", get(handle_metrics))
        .with_state(state);

    let addr: SocketAddr = format!("{host}:{port}").parse()?;
    info!("murmur listening on http://{addr}");
    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}
