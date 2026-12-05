mod audio;
mod bench;
mod config;
mod engine;
mod g2p;
mod gpu;
mod pt;
mod server;
mod verify;
mod voices;
mod weights;

use crate::audio::{AudioFormat, encode_full, f32_to_i16, trim_silence_and_adjust_timestamps};
use crate::config::{find_existing_model_dir, resolve_model_dir};
use crate::engine::KokoroEngine;
use crate::g2p::{NormalizationOptions, chunk_english_text, join_timestamps};
use crate::server::AppState;
use crate::voices::{VoiceManager, is_british};
use crate::weights::QuantMode;
use anyhow::Result;
use clap::{Parser, Subcommand};
use std::path::PathBuf;
use std::sync::Arc;
use tracing_subscriber::EnvFilter;

#[derive(Parser)]
#[command(
    name = "murmur",
    version,
    about = "Dedicated Rust GPU inference engine (CUDA & ROCm) for hexgrad/Kokoro-82M"
)]
struct Cli {
    /// Local path to Kokoro-82M snapshot (auto-resolves from HuggingFace cache if omitted).
    #[arg(long, env = "MURMUR_MODEL_DIR", global = true)]
    model_dir: Option<PathBuf>,

    /// GPU device ordinal.
    #[arg(long, default_value_t = 0, env = "MURMUR_DEVICE", global = true)]
    device: i32,

    /// Compute precision for heavy Conv1d/Linear layers (`fp32`, `bf16`, `int8`).
    #[arg(long, value_enum, default_value_t = QuantMode::Int8, env = "MURMUR_QUANT", global = true)]
    quant: QuantMode,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run the OpenAI-compatible + captioned-speech HTTP server.
    Serve {
        #[arg(long, default_value = "0.0.0.0", env = "MURMUR_HOST")]
        host: String,
        #[arg(long, default_value_t = 8880, env = "MURMUR_PORT")]
        port: u16,
        #[arg(long, default_value = "af_heart", env = "MURMUR_DEFAULT_VOICE")]
        default_voice: String,
    },
    /// Synthesize text (or raw IPA phonemes) to an audio file (+ optional JSON timestamps).
    Synthesize {
        /// Input text (or IPA phonemes when `--phonemes` is set).
        text: String,
        #[arg(short, long, default_value = "af_heart")]
        voice: String,
        #[arg(short, long, default_value_t = 1.0)]
        speed: f32,
        #[arg(short, long, default_value = "output.wav")]
        out: PathBuf,
        #[arg(long)]
        format: Option<String>,
        #[arg(long)]
        phonemes: bool,
        #[arg(long)]
        timestamps_out: Option<PathBuf>,
        #[arg(long)]
        deterministic: bool,
    },
    /// Verify determinism, G2P timestamps, and optional PyTorch oracle parity.
    Verify {
        #[arg(long)]
        oracle: Option<PathBuf>,
    },
    /// Benchmark end-to-end synthesis latency and RTFx.
    Bench {
        #[arg(long, default_value_t = 3)]
        warmup: usize,
        #[arg(long, default_value_t = 10)]
        iters: usize,
    },
    /// List available voice packs.
    Voices,
}

#[tokio::main]
async fn main() -> Result<()> {
    let _ = rustls_graviola::default_provider().install_default();

    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();

    if let Commands::Voices = cli.command {
        let vm = VoiceManager::with_optional_model_dir(find_existing_model_dir(
            cli.model_dir.as_deref(),
        ));
        for v in vm.list_voices() {
            println!("{v}");
        }
        return Ok(());
    }

    let model_dir = resolve_model_dir(cli.model_dir.as_deref())?;

    match cli.command {
        Commands::Voices => unreachable!(),
        Commands::Verify { oracle } => {
            let mut engine = KokoroEngine::load(&model_dir, cli.device, cli.quant)?;
            let voices = VoiceManager::new(model_dir);
            verify::run_verify(&mut engine, &voices, oracle.as_deref())
        }
        Commands::Bench { warmup, iters } => {
            let mut engine = KokoroEngine::load(&model_dir, cli.device, cli.quant)?;
            let voices = VoiceManager::new(model_dir);
            bench::run_bench(&mut engine, &voices, warmup, iters)
        }
        Commands::Synthesize {
            text,
            voice,
            speed,
            out,
            format,
            phonemes,
            timestamps_out,
            deterministic,
        } => {
            let mut engine = KokoroEngine::load(&model_dir, cli.device, cli.quant)?;
            let voices = VoiceManager::new(model_dir);
            let (resolved, pack) = voices.get(&voice)?;
            let fmt_str = format
                .or_else(|| out.extension().and_then(|e| e.to_str()).map(str::to_string))
                .unwrap_or_else(|| "wav".to_string());
            let fmt = AudioFormat::parse(&fmt_str)?;

            let mut all_pcm = Vec::new();
            let mut all_ts = Vec::new();
            let mut offset_s = 0.0f64;

            if phonemes {
                let ref_s = pack.style_for_len(text.chars().count());
                let res = engine.forward_phonemes(&text, ref_s, speed, deterministic, false)?;
                all_pcm.extend_from_slice(&f32_to_i16(&res.audio, 1.0));
            } else {
                let british = is_british(None, &resolved);
                let chunks = chunk_english_text(&text, british, &NormalizationOptions::default());
                let total = chunks.len();
                for (idx, chunk) in chunks.into_iter().enumerate() {
                    let ref_s = pack.style_for_len(chunk.phonemes.chars().count());
                    let res = engine.forward_phonemes(
                        &chunk.phonemes,
                        ref_s,
                        speed,
                        deterministic,
                        false,
                    )?;
                    let mut ts = join_timestamps(&chunk.tokens, &res.pred_dur);
                    let pcm = f32_to_i16(&res.audio, 1.0);
                    let trimmed = trim_silence_and_adjust_timestamps(
                        &pcm,
                        &chunk.graphemes,
                        speed,
                        idx + 1 == total,
                        Some(&mut ts),
                    );
                    for w in &mut ts {
                        w.start_time = ((w.start_time + offset_s) * 1000.0).round() / 1000.0;
                        w.end_time = ((w.end_time + offset_s) * 1000.0).round() / 1000.0;
                    }
                    offset_s += trimmed.len() as f64 / config::SAMPLE_RATE as f64;
                    all_pcm.extend_from_slice(&trimmed);
                    all_ts.extend(ts);
                }
            }
            let bytes = encode_full(&all_pcm, fmt)?;
            std::fs::write(&out, &bytes)?;
            println!(
                "Wrote {} ({:.2}s, {} bytes, {})",
                out.display(),
                all_pcm.len() as f64 / config::SAMPLE_RATE as f64,
                bytes.len(),
                fmt.extension()
            );
            if let Some(ts_path) = timestamps_out {
                std::fs::write(&ts_path, serde_json::to_string_pretty(&all_ts)?)?;
                println!("Wrote {} timestamps to {}", all_ts.len(), ts_path.display());
            }
            Ok(())
        }
        Commands::Serve {
            host,
            port,
            default_voice,
        } => {
            // Warm up embedded English G2P lexicon and neural OOV model before binding HTTP port
            g2p::warmup(is_british(None, &default_voice));
            let engine = KokoroEngine::load(&model_dir, cli.device, cli.quant)?;
            let voices = VoiceManager::new(model_dir);
            let _ = voices.get(&default_voice)?;
            let state = Arc::new(AppState::new(engine, voices, default_voice));
            server::serve(state, &host, port).await
        }
    }
}

#[cfg(test)]
mod gpu_tests {
    use super::*;

    #[test]
    fn gpu_w8a8_gemm_and_signal_kernels() {
        let info = gpu::init_device(0).expect("GPU device 0");
        gpu::launch::preload_module().expect("load kernel module");
        let stream = gpu::new_stream().expect("stream");
        println!(
            "Testing GPU kernels on {} ({} SMs)",
            info.arch, info.sm_count
        );

        // 1. Test W8A8 INT8 Tensor Core GEMM (f32 output + fused bias + fused residual)
        let (m, n, k) = (96usize, 128usize, 192usize);
        let x_f32: Vec<f32> = (0..m * k)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
            .collect();
        let w_f32: Vec<f32> = (0..n * k)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.04)
            .collect();
        let bias: Vec<f32> = (0..n).map(|i| (i as f32) * 0.01 - 0.5).collect();
        let res: Vec<f32> = (0..m * n).map(|i| ((i % 7) as f32) * 0.1).collect();

        let mut w_q = vec![0i8; n * k];
        let mut sw = vec![0.0f32; n];
        for row in 0..n {
            let slice = &w_f32[row * k..(row + 1) * k];
            let amax = slice.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
            sw[row] = amax / 127.0;
            for c in 0..k {
                w_q[row * k + c] =
                    (slice[c] / sw[row]).clamp(-127.0, 127.0).round_ties_even() as i8;
            }
        }

        let d_x = gpu::upload(&stream, &x_f32).unwrap();
        let mut d_xq = gpu::alloc::<i8>(&stream, m * k).unwrap();
        let mut d_sx = gpu::alloc::<f32>(&stream, m).unwrap();
        let d_wq = gpu::upload(&stream, &w_q).unwrap();
        let d_sw = gpu::upload(&stream, &sw).unwrap();
        let d_b = gpu::upload(&stream, &bias).unwrap();
        let d_r = gpu::upload(&stream, &res).unwrap();
        let mut d_y = gpu::alloc::<f32>(&stream, m * n).unwrap();

        gpu::ops::quantize_rows_i8(
            &stream,
            d_x.as_view(),
            d_xq.as_view_mut(),
            d_sx.as_view_mut(),
            m,
            k,
            k,
        )
        .unwrap();
        gpu::ops::gemm_w8a8_i8_f32(
            &stream,
            d_xq.as_view(),
            d_sx.as_view(),
            d_wq.as_view(),
            d_sw.as_view(),
            Some(d_b.as_view()),
            Some(d_r.as_view()),
            d_y.as_view_mut(),
            m,
            n,
            k,
        )
        .unwrap();

        let got_xq = gpu::download(&stream, d_xq.as_view(), m * k).unwrap();
        let got_sx = gpu::download(&stream, d_sx.as_view(), m).unwrap();
        let got_y = gpu::download(&stream, d_y.as_view(), m * n).unwrap();

        let mut max_err = 0.0f32;
        for row in 0..m {
            for col in 0..n {
                let mut acc = 0i32;
                for kk in 0..k {
                    acc += (got_xq[row * k + kk] as i32) * (w_q[col * k + kk] as i32);
                }
                let expected =
                    (acc as f32) * got_sx[row] * sw[col] + bias[col] + res[row * n + col];
                max_err = max_err.max((got_y[row * n + col] - expected).abs());
            }
        }
        assert!(max_err < 1e-5, "W8A8 GEMM max_err = {max_err}");

        // 2. Test AdaIN1d + Snake1D stats parity
        let (t_len, c_dim) = (1024usize, 64usize);
        let inp: Vec<f32> = (0..t_len * c_dim)
            .map(|i| ((i * 13 % 97) as f32 - 48.0) * 0.03)
            .collect();
        let gb: Vec<f32> = (0..2 * c_dim)
            .map(|i| if i < c_dim { 0.2 } else { -0.1 })
            .collect();
        let alpha = vec![1.5f32; c_dim];
        let d_inp = gpu::upload(&stream, &inp).unwrap();
        let d_gb = gpu::upload(&stream, &gb).unwrap();
        let d_alpha = gpu::upload(&stream, &alpha).unwrap();
        let mut d_part = gpu::alloc::<f32>(&stream, 32 * c_dim * 3).unwrap();
        let mut d_mean = gpu::alloc::<f32>(&stream, c_dim).unwrap();
        let mut d_istd = gpu::alloc::<f32>(&stream, c_dim).unwrap();
        let mut d_out = gpu::alloc::<f32>(&stream, t_len * c_dim).unwrap();

        gpu::ops::adain1d_act(
            &stream,
            d_inp.as_view(),
            d_gb.as_view(),
            Some(d_alpha.as_view()),
            d_part.as_view_mut(),
            d_mean.as_view_mut(),
            d_istd.as_view_mut(),
            d_out.as_view_mut(),
            t_len,
            c_dim,
            2,
            0.0,
        )
        .unwrap();
        let got_out = gpu::download(&stream, d_out.as_view(), t_len * c_dim).unwrap();
        // Verify channel 0 manually
        let mean0: f32 = (0..t_len).map(|t| inp[t * c_dim]).sum::<f32>() / t_len as f32;
        let var0: f32 = (0..t_len)
            .map(|t| (inp[t * c_dim] - mean0).powi(2))
            .sum::<f32>()
            / t_len as f32;
        let inv0 = 1.0 / (var0 + 1e-5).sqrt();
        let xt0 = 1.2 * ((inp[0] - mean0) * inv0) - 0.1;
        let expected0 = xt0 + (1.5 * xt0).sin().powi(2) / 1.5;
        assert!(
            (got_out[0] - expected0).abs() < 1e-4,
            "AdaIN+Snake mismatch: got={} expected={}",
            got_out[0],
            expected0
        );
    }
}
