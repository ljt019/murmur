//! End-to-end throughput & latency benchmark suite (`murmur bench`).

use crate::config::SAMPLE_RATE;
use crate::engine::KokoroEngine;
use crate::voices::VoiceManager;
use anyhow::{Result, bail};
use std::time::Instant;

pub fn run_bench(
    engine: &mut KokoroEngine,
    voices: &VoiceManager,
    warmup: usize,
    iters: usize,
) -> Result<()> {
    if iters == 0 {
        bail!("--iters must be at least 1");
    }
    let (_, pack) = voices.get("af_heart")?;
    let max_ps: String = "ðə kwˈɪk bɹˈWn fˈɑks ʤˈʌmps ˈOvɚ ðə lˈAzI dˈɔɡ. "
        .repeat(9)
        .chars()
        .take(450)
        .collect();
    let cases: [(&str, &str); 4] = [
        ("short (14 ph)", "həlˈO wˈɜɹld!"),
        (
            "medium (49 ph)",
            "ðə kwˈɪk bɹˈWn fˈɑks ʤˈʌmps ˈOvɚ ðə lˈAzI dˈɔɡ.",
        ),
        (
            "long (93 ph)",
            "mˈɜɹmɚ ɪz ɐ dˈɛdᵻkˌAtᵻd ɹˈʌst ʤˌiːpˌiːjˈuː ˈɪnfɚɹəns ˈɛnʤən bˈɪlt ɪksklˈusɪvli fɔɹ kˈOkəɹO.",
        ),
        ("max (450 ph)", &max_ps),
    ];

    println!(
        "=== murmur bench ({}, {}, warmup={warmup}, iters={iters}) ===",
        engine.gpu_info.arch,
        engine.weights.quant.name()
    );
    println!(
        "{:<18} {:>9} {:>9} {:>9} {:>9}",
        "Workload", "p50 (ms)", "p95 (ms)", "Audio (s)", "RTFx"
    );
    println!("{}", "-".repeat(58));

    for (label, ps) in cases {
        let ref_s = pack.style_for_len(ps.chars().count());
        for _ in 0..warmup {
            let _ = engine.forward_phonemes(ps, ref_s, 1.0, false, false)?;
        }
        let mut times = Vec::with_capacity(iters);
        let mut audio_len = 0usize;
        for _ in 0..iters {
            let t0 = Instant::now();
            let out = engine.forward_phonemes(ps, ref_s, 1.0, false, false)?;
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
            audio_len = out.audio.len();
        }
        times.sort_by(|a, b| a.total_cmp(b));
        let p50 = times[times.len() / 2];
        let p95 = times[((times.len() * 95) / 100).min(times.len() - 1)];
        let audio_s = audio_len as f64 / SAMPLE_RATE as f64;
        let rtfx = audio_s / (p50 / 1000.0);
        println!("{label:<18} {p50:>9.2} {p95:>9.2} {audio_s:>9.2} {rtfx:>8.1}x");
    }
    Ok(())
}
