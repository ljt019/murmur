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

use crate::audio::{AudioFormat, encode_full, f32_to_i16, postprocess_chunk};
use crate::config::{find_existing_model_dir, resolve_model_dir};
use crate::engine::{KokoroEngine, max_phonemes_for_speed};
use crate::g2p::{NormalizationOptions, chunk_english_text_capped};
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

    /// Hard VRAM ceiling in MiB for preallocated weights + scratch (flat footprint, zero runtime GPU allocs).
    #[arg(long, env = "MURMUR_MAX_VRAM_MB", global = true)]
    max_vram_mb: Option<usize>,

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
    let load_runtime = || -> Result<(KokoroEngine, VoiceManager)> {
        let model_dir = resolve_model_dir(cli.model_dir.as_deref())?;
        let engine = KokoroEngine::load(&model_dir, cli.device, cli.quant, cli.max_vram_mb)?;
        Ok((
            engine,
            VoiceManager::with_optional_model_dir(Some(model_dir)),
        ))
    };

    match cli.command {
        Commands::Voices => {
            let vm = VoiceManager::with_optional_model_dir(find_existing_model_dir(
                cli.model_dir.as_deref(),
            ));
            for v in vm.list_voices() {
                println!("{v}");
            }
            Ok(())
        }
        Commands::Verify { oracle } => {
            let (mut engine, voices) = load_runtime()?;
            verify::run_verify(&mut engine, &voices, oracle.as_deref())
        }
        Commands::Bench { warmup, iters } => {
            let (mut engine, voices) = load_runtime()?;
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
            let (mut engine, voices) = load_runtime()?;
            let (resolved, pack) = voices.get(&voice)?;
            let fmt = AudioFormat::parse(
                format
                    .as_deref()
                    .or_else(|| out.extension().and_then(|e| e.to_str()))
                    .unwrap_or("wav"),
            )?;

            let mut all_pcm = Vec::new();
            let mut all_ts = Vec::new();
            let mut offset_s = 0.0f64;

            if phonemes {
                let ref_s = pack.style_for_len(text.chars().count());
                let res = engine.forward_phonemes(&text, ref_s, speed, deterministic, false)?;
                all_pcm.extend_from_slice(&f32_to_i16(&res.audio, 1.0));
            } else {
                let british = is_british(None, &resolved);
                let max_ph = max_phonemes_for_speed(engine.max_frames, speed);
                let chunks = chunk_english_text_capped(
                    &text,
                    british,
                    &NormalizationOptions::default(),
                    max_ph,
                );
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
                    let (trimmed, ts) = postprocess_chunk(
                        &res.audio,
                        &res.pred_dur,
                        &chunk,
                        1.0,
                        speed,
                        idx + 1 == total,
                        true,
                        &mut offset_s,
                    );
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
            // Warm up embedded English G2P lexicon, neural OOV model, and GPU/BLAS before binding
            g2p::warmup(is_british(None, &default_voice));
            let (mut engine, voices) = load_runtime()?;
            let (_, pack) = voices.get(&default_voice)?;
            let _ = engine.forward_phonemes("həloʊ", pack.style_for_len(5), 1.0, true, false)?;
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
        gpu::init_device(0).expect("GPU device 0");
        gpu::launch::preload_module().expect("load kernel module");
        let stream = gpu::new_stream().expect("stream");

        // 1. Test W8A8 INT8 Tensor Core GEMM across tile-boundary & non-aligned shapes
        //    (covers all CUDA C0/C4/C5 and ROCm tile dispatch paths + c_in==128 fast path).
        for (m, n, k) in [
            (1usize, 64usize, 64usize),
            (7, 64, 128),
            (47, 128, 64),
            (48, 64, 128),
            (63, 128, 192),
            (65, 192, 64),
            (129, 128, 128),
        ] {
            let x_f32: Vec<f32> = (0..m * k)
                .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
                .collect();
            let w_f32: Vec<f32> = (0..n * k)
                .map(|i| ((i % 23) as f32 - 11.0) * 0.04)
                .collect();
            let bias: Vec<f32> = (0..n).map(|i| (i as f32) * 0.01 - 0.5).collect();
            let res: Vec<f32> = (0..m * n).map(|i| ((i % 7) as f32) * 0.1).collect();
            let (w_q, sw) = weights::quantize_rows_i8_host(&w_f32, n, k, k);

            let d_x = gpu::upload(&stream, &x_f32).unwrap();
            let mut d_xq = gpu::alloc::<i8>(&stream, m * k).unwrap();
            let mut d_sx = gpu::alloc::<f32>(&stream, m).unwrap();
            let d_wq = gpu::upload(&stream, &w_q).unwrap();
            let d_sw = gpu::upload(&stream, &sw).unwrap();
            let d_b = gpu::upload(&stream, &bias).unwrap();
            let d_r = gpu::upload(&stream, &res).unwrap();
            let mut d_y = gpu::alloc::<f32>(&stream, m * n).unwrap();

            gpu::ops::im2col_quant_i8(
                &stream,
                d_x.as_view(),
                d_xq.as_view_mut(),
                d_sx.as_view_mut(),
                m,
                0,
                m,
                gpu::ops::Conv1dGeom::dense(k),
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

            let got_xq = gpu::download(&stream, d_xq.as_view()).unwrap();
            let got_sx = gpu::download(&stream, d_sx.as_view()).unwrap();
            let got_y = gpu::download(&stream, d_y.as_view()).unwrap();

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
            assert!(
                max_err < 1e-5,
                "W8A8 GEMM ({m}x{n}x{k}) max_err = {max_err}"
            );
        }

        // 2. Test AdaIN1d + Snake1D / LeakyReLU parity across boundary T and C lengths
        for (t_len, c_dim, snake) in [
            (1usize, 33usize, false),
            (7, 64, true),
            (63, 128, false),
            (1024, 64, true),
        ] {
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
                None,
                snake.then(|| d_alpha.as_view()),
                d_part.as_view_mut(),
                d_mean.as_view_mut(),
                d_istd.as_view_mut(),
                d_out.as_view_mut(),
                t_len,
                c_dim,
            )
            .unwrap();
            let got_out = gpu::download(&stream, d_out.as_view()).unwrap();
            let mean0: f32 = (0..t_len).map(|t| inp[t * c_dim]).sum::<f32>() / t_len as f32;
            let var0: f32 = (0..t_len)
                .map(|t| (inp[t * c_dim] - mean0).powi(2))
                .sum::<f32>()
                / t_len as f32;
            let inv0 = 1.0 / (var0 + 1e-5).sqrt();
            let xt0 = 1.2 * ((inp[0] - mean0) * inv0) - 0.1;
            let expected0 = if snake {
                xt0 + (1.5 * xt0).sin().powi(2) / 1.5
            } else if xt0 >= 0.0 {
                xt0
            } else {
                0.2 * xt0
            };
            assert!(
                (got_out[0] - expected0).abs() < 1e-4,
                "AdaIN ({t_len}x{c_dim}, snake={snake}) mismatch: got={} expected={expected0}",
                got_out[0],
            );
        }
    }
}
