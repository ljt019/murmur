//! Verification suite (`murmur verify`):
//! - Deterministic reproducibility (0.000e0 drift across repeated runs)
//! - Reference parity against PyTorch `KModel` oracle (`scripts/ref_oracle.py --out oracle.json`)
//! - Word-level timestamp alignment verification

use crate::engine::KokoroEngine;
use crate::g2p::{NormalizationOptions, chunk_english_text, join_timestamps};
use crate::voices::VoiceManager;
use crate::weights::QuantMode;
use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::fs;
use std::path::Path;

#[derive(Deserialize)]
struct StageSummary {
    shape: Vec<usize>,
    l2: f64,
    #[allow(dead_code)]
    mean: f64,
    #[allow(dead_code)]
    std: f64,
    head: Vec<f32>,
}

#[derive(Deserialize)]
struct OracleStages {
    bert_dur: StageSummary,
    d_en: StageSummary,
    d: StageSummary,
    #[serde(rename = "F0_pred")]
    f0_pred: StageSummary,
    #[serde(rename = "N_pred")]
    n_pred: StageSummary,
    t_en: StageSummary,
    audio: StageSummary,
}

#[derive(Deserialize)]
struct OracleCase {
    name: String,
    voice: String,
    speed: f32,
    phonemes: String,
    pred_dur: Vec<i32>,
    stages: OracleStages,
    audio_len: usize,
    audio_f32: Vec<f32>, // subsampled every 16 samples
}

#[derive(Deserialize)]
struct OracleFile {
    #[allow(dead_code)]
    model: String,
    cases: Vec<OracleCase>,
}

fn l2_norm(v: &[f32]) -> f64 {
    v.iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        .sqrt()
}

fn pearson_and_snr(got: &[f32], expected: &[f32]) -> (f64, f64, f32) {
    let n = got.len().min(expected.len());
    if n == 0 {
        return (0.0, 0.0, 0.0);
    }
    let mut sum_x = 0.0f64;
    let mut sum_y = 0.0f64;
    for i in 0..n {
        sum_x += got[i] as f64;
        sum_y += expected[i] as f64;
    }
    let mx = sum_x / n as f64;
    let my = sum_y / n as f64;
    let mut num = 0.0f64;
    let mut dx2 = 0.0f64;
    let mut dy2 = 0.0f64;
    let mut sig_pow = 0.0f64;
    let mut err_pow = 0.0f64;
    let mut max_abs = 0.0f32;
    for i in 0..n {
        let x = got[i] as f64;
        let y = expected[i] as f64;
        num += (x - mx) * (y - my);
        dx2 += (x - mx) * (x - mx);
        dy2 += (y - my) * (y - my);
        sig_pow += y * y;
        err_pow += (x - y) * (x - y);
        max_abs = max_abs.max((got[i] - expected[i]).abs());
    }
    let corr = if dx2 > 0.0 && dy2 > 0.0 {
        num / (dx2.sqrt() * dy2.sqrt())
    } else {
        0.0
    };
    let snr = if err_pow > 0.0 {
        10.0 * (sig_pow / err_pow).log10()
    } else {
        999.0
    };
    (corr, snr, max_abs)
}

pub fn run_verify(
    engine: &mut KokoroEngine,
    voices: &VoiceManager,
    oracle_path: Option<&Path>,
) -> Result<()> {
    println!(
        "=== murmur verify ({}, {}) ===",
        engine.gpu_info.arch,
        engine.quant_mode().name()
    );

    // 1. Determinism check (exact 0.000e0 drift across repeated runs)
    let (_, pack) = voices.get("af_heart")?;
    let ps = "həlˈO wˈɜɹld!";
    let ref_s = pack.style_for_len(ps.chars().count());
    let run1 = engine.forward_phonemes(ps, ref_s, 1.0, true, false)?;
    let run2 = engine.forward_phonemes(ps, ref_s, 1.0, true, false)?;
    assert_eq!(run1.pred_dur, run2.pred_dur, "pred_dur non-deterministic");
    let max_drift = run1
        .audio
        .iter()
        .zip(&run2.audio)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!(
        "[PASS] determinism: {} samples ({:.2}s), max_drift = {:.3e}",
        run1.audio.len(),
        run1.audio.len() as f64 / 24000.0,
        max_drift
    );
    if max_drift > 0.0 {
        bail!("determinism failed: max_drift = {max_drift}");
    }

    // 2. End-to-end pure-Rust G2P + timestamp alignment check
    let text = "Hello world! Kokoro runs at twenty four kilohertz for $0.00 in pure Rust.";
    let mut chunks = chunk_english_text(text, false, &NormalizationOptions::default());
    assert!(!chunks.is_empty());
    let c0 = &mut chunks[0];
    let s0 = pack.style_for_len(c0.phonemes.chars().count());
    let out0 = engine.forward_phonemes(&c0.phonemes, s0, 1.0, true, false)?;
    let ts = join_timestamps(&mut c0.tokens, &out0.pred_dur);
    let audio_dur = out0.audio.len() as f64 / 24000.0;
    if ts.is_empty() {
        bail!("G2P produced zero word timestamps");
    }
    let mut prev_start = -1.0f64;
    for w in &ts {
        if w.start_time < prev_start || w.end_time < w.start_time {
            bail!("non-monotonic timestamp: {w:?}");
        }
        prev_start = w.start_time;
    }
    println!(
        "[PASS] G2P + timestamps: {} words over {:.2}s (first={:?} {:.2}..{:.2}s, last={:?} {:.2}..{:.2}s)",
        ts.len(),
        audio_dur,
        ts.first().unwrap().word,
        ts.first().unwrap().start_time,
        ts.first().unwrap().end_time,
        ts.last().unwrap().word,
        ts.last().unwrap().start_time,
        ts.last().unwrap().end_time,
    );

    // 3. PyTorch reference oracle check
    if let Some(opath) = oracle_path {
        let raw = fs::read_to_string(opath)
            .with_context(|| format!("reading oracle {}", opath.display()))?;
        let oracle: OracleFile = serde_json::from_str(&raw)?;
        println!(
            "\n--- Reference Oracle Parity ({} cases) ---",
            oracle.cases.len()
        );

        let (min_corr, min_snr) = match engine.quant_mode() {
            QuantMode::Fp32 => (0.9998, 35.0),
            QuantMode::Bf16 => (0.999, 30.0),
            QuantMode::Int8 => (0.995, 20.0),
        };

        for case in &oracle.cases {
            let (_, vpack) = voices.get(&case.voice)?;
            let rs = vpack.style_for_len(case.phonemes.chars().count());
            let out = engine.forward_phonemes(&case.phonemes, rs, case.speed, true, true)?;
            let trace = out.trace.as_ref().unwrap();

            let dur_exact = out.pred_dur == case.pred_dur;
            let got_sub: Vec<f32> = out.audio.iter().step_by(16).copied().collect();
            let (corr, snr, max_abs) = pearson_and_snr(&got_sub, &case.audio_f32);

            let check_stage = |name: &str, v: &[f32], s: &StageSummary| {
                let got_l2 = l2_norm(v);
                let rel = (got_l2 - s.l2).abs() / s.l2.max(1e-9);
                println!(
                    "    stage {:8}: shape={:?} l2={:.4} (ref {:.4}, rel={:.2e}) head0={:.4} (ref {:.4})",
                    name,
                    s.shape,
                    got_l2,
                    s.l2,
                    rel,
                    v.first().copied().unwrap_or(0.0),
                    s.head.first().copied().unwrap_or(0.0)
                );
            };
            println!(
                "  case {:16} dur_match={} len={} (ref {}) corr={:.6} snr={:.2} dB max_abs={:.4e}",
                case.name,
                dur_exact,
                out.audio.len(),
                case.audio_len,
                corr,
                snr,
                max_abs
            );
            check_stage("bert_dur", &trace.bert_dur, &case.stages.bert_dur);
            check_stage("d_en", &trace.d_en, &case.stages.d_en);
            check_stage("d", &trace.d, &case.stages.d);
            check_stage("F0_pred", &trace.f0_pred, &case.stages.f0_pred);
            check_stage("N_pred", &trace.n_pred, &case.stages.n_pred);
            check_stage("t_en", &trace.t_en, &case.stages.t_en);
            check_stage("audio", &out.audio, &case.stages.audio);

            if !dur_exact {
                bail!(
                    "{} pred_dur mismatch on {}: got {:?} vs ref {:?}",
                    engine.quant_mode().name(),
                    case.name,
                    out.pred_dur,
                    case.pred_dur
                );
            }
            if corr < min_corr || snr < min_snr {
                bail!(
                    "oracle parity below threshold on {}: corr={corr:.6} (min {min_corr}), snr={snr:.2} dB (min {min_snr})",
                    case.name
                );
            }
        }
        println!("\n[PASS] All {} oracle cases passed!", oracle.cases.len());
    }

    Ok(())
}
