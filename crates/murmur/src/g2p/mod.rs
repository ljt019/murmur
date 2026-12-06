//! Pure-Rust English G2P pipeline backed by [`loqui_g2p`] (Misaki 0.9.4 lexicons + Penn Treebank
//! POS tagger + embedded pure-Rust neural OOV fallback, zero FFI), paired with Kokoro-FastAPI text
//! normalization, 510-phoneme chunking, and `join_timestamps` word alignment.

pub mod normalize;

use crate::config::MAX_PHONEMES;
use loqui_g2p::{Dialect, G2p, OovFallback, PhonemeToken as MToken};
pub use normalize::{NormalizationOptions, normalize_text};
use serde::Serialize;
use std::sync::OnceLock;

#[derive(Debug, Clone, Serialize)]
pub struct WordTimestamp {
    pub word: String,
    pub start_time: f64,
    pub end_time: f64,
}

#[derive(Debug, Clone)]
pub struct PhonemeChunk {
    pub graphemes: String,
    pub phonemes: String,
    pub tokens: Vec<MToken>,
}

fn g2p_for_dialect(british: bool) -> &'static G2p {
    static US: OnceLock<G2p> = OnceLock::new();
    static GB: OnceLock<G2p> = OnceLock::new();
    let (slot, dialect) = if british {
        (&GB, Dialect::British)
    } else {
        (&US, Dialect::American)
    };
    slot.get_or_init(|| {
        G2p::new(dialect, OovFallback::Neural).expect("initialize embedded English G2P")
    })
}

/// Eagerly parses the embedded G2P lexicon and neural fallback weights so the first HTTP request
/// incurs zero cold-start latency.
pub fn warmup(british: bool) {
    let _ = g2p_for_dialect(british);
}

fn join_tokens(tokens: &[MToken], field: impl Fn(&MToken) -> &str) -> String {
    let mut s = String::new();
    for t in tokens {
        s.push_str(field(t));
        if t.whitespace {
            s.push(' ');
        }
    }
    s.trim().to_string()
}

pub fn tokens_to_ps(tokens: &[MToken]) -> String {
    join_tokens(tokens, |t| &t.phonemes)
}

fn waterfall_last(tokens: &[MToken], next_count: usize, max_ph: usize) -> usize {
    const WATERFALL: [&str; 3] = ["!.?…", ":;", ",—"];
    const BUMPS: [&str; 2] = [")", "”"];
    for w in WATERFALL {
        if let Some(mut z) = tokens
            .iter()
            .enumerate()
            .rev()
            .find(|(_, t)| t.phonemes.chars().count() == 1 && w.contains(t.phonemes.as_str()))
            .map(|(i, _)| i)
        {
            z += 1;
            if z < tokens.len() && BUMPS.contains(&tokens[z].phonemes.as_str()) {
                z += 1;
            }
            if next_count.saturating_sub(tokens_to_ps(&tokens[..z]).chars().count()) <= max_ph {
                return z;
            }
        }
    }
    tokens.len()
}

/// Pushes a non-empty chunk while guaranteeing `phonemes.chars().count() <= max_ph` and
/// keeping `tokens` aligned with `phonemes` (even if a single OOV token exceeds `max_ph`).
fn push_chunk(chunks: &mut Vec<PhonemeChunk>, tokens: Vec<MToken>, max_ph: usize) {
    let mut ps = tokens_to_ps(&tokens);
    if ps.is_empty() {
        return;
    }
    let kept = if ps.chars().count() <= max_ph {
        tokens
    } else {
        // Trim tokens in lockstep with max_ph so timestamps remain aligned with audio.
        let mut kept = Vec::new();
        let mut used = 0usize;
        for mut t in tokens {
            let ph_len = t.phonemes.chars().count();
            if used + ph_len <= max_ph {
                used += ph_len + usize::from(t.whitespace);
                kept.push(t);
            } else {
                if kept.is_empty() {
                    // Single oversized token: clamp its own phonemes so the engine never exceeds cap.
                    t.phonemes = t.phonemes.chars().take(max_ph).collect();
                    t.whitespace = false;
                    kept.push(t);
                }
                break;
            }
        }
        ps = tokens_to_ps(&kept);
        kept
    };
    if !ps.is_empty() {
        chunks.push(PhonemeChunk {
            graphemes: join_tokens(&kept, |t| &t.text),
            phonemes: ps,
            tokens: kept,
        });
    }
}

/// Splits English text into `<= MAX_PHONEMES` chunks, preferring sentence/clause boundaries.
pub fn chunk_english_text(
    text: &str,
    british: bool,
    norm_opts: &NormalizationOptions,
) -> Vec<PhonemeChunk> {
    chunk_english_text_capped(text, british, norm_opts, MAX_PHONEMES)
}

/// Splits English text into `<= max_ph` phoneme chunks (clamped to `1..=MAX_PHONEMES`), preferring
/// sentence/clause boundaries (mirroring `KPipeline.en_tokenize` and Kokoro-FastAPI's window).
pub fn chunk_english_text_capped(
    text: &str,
    british: bool,
    norm_opts: &NormalizationOptions,
    max_ph: usize,
) -> Vec<PhonemeChunk> {
    let max_ph = max_ph.clamp(1, MAX_PHONEMES);
    let flush_at = 180.min(max_ph / 2).max(1);
    let g2p = g2p_for_dialect(british);
    let mut chunks = Vec::new();
    for para in text.split('\n') {
        let para = para.trim();
        if para.is_empty() {
            continue;
        }
        let tokens = g2p.tokens(&normalize_text(para, norm_opts));
        let mut tks: Vec<MToken> = Vec::new();
        let mut pcount = 0usize;

        for t in tokens {
            let next_len = t.phonemes.chars().count();
            let next_pcount = pcount + next_len;
            if next_pcount > max_ph && !tks.is_empty() {
                let z = waterfall_last(&tks, next_pcount, max_ph);
                let head: Vec<MToken> = tks.drain(..z).collect();
                push_chunk(&mut chunks, head, max_ph);
                pcount = tokens_to_ps(&tks).chars().count();
            }
            pcount += next_len + usize::from(t.whitespace);
            let is_sentence_end = next_len == 1 && "!.?…".contains(t.phonemes.as_str());
            tks.push(t);
            // Flush at sentence boundaries once past ~180 phonemes for low streaming TTFB
            // (matches Kokoro-FastAPI's smart_split target window of 175..250 tokens).
            if is_sentence_end && pcount >= flush_at {
                push_chunk(&mut chunks, std::mem::take(&mut tks), max_ph);
                pcount = 0;
            }
        }
        if !tks.is_empty() {
            push_chunk(&mut chunks, tks, max_ph);
        }
    }
    chunks
}

/// Exact port of `KPipeline.join_timestamps` (`MAGIC_DIVISOR = 80`).
/// Maps `pred_dur` (`[L]` frames, where 1 frame = 600 samples = 1/40 s) onto `tokens`.
pub fn join_timestamps(tokens: &[MToken], pred_dur: &[i32]) -> Vec<WordTimestamp> {
    const MAGIC_DIVISOR: f64 = 80.0;
    if tokens.is_empty() || pred_dur.len() < 3 {
        return Vec::new();
    }
    let mut left: i64 = 2 * (pred_dur[0] as i64 - 3).max(0);
    let mut right: i64 = left;
    let mut i: usize = 1;
    let mut out = Vec::new();

    for t in tokens {
        if i >= pred_dur.len() - 1 {
            break;
        }
        let ph_len = t.phonemes.chars().count();
        if ph_len == 0 {
            if t.whitespace {
                i += 1;
                if i < pred_dur.len() {
                    left = right + pred_dur[i] as i64;
                    right = left + pred_dur[i] as i64;
                    i += 1;
                }
            }
            continue;
        }
        let j = i + ph_len;
        if j >= pred_dur.len() {
            break;
        }
        let start_ts = left as f64 / MAGIC_DIVISOR;
        let token_dur: i64 = pred_dur[i..j].iter().map(|&d| d as i64).sum();
        let space_dur: i64 = if t.whitespace { pred_dur[j] as i64 } else { 0 };
        left = right + (2 * token_dur) + space_dur;
        let end_ts = left as f64 / MAGIC_DIVISOR;
        right = left + space_dur;
        i = j + usize::from(t.whitespace);

        let w = t.text.trim();
        if !w.is_empty() {
            out.push(WordTimestamp {
                word: w.to_string(),
                start_time: start_ts,
                end_time: end_ts,
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g2p_matches_misaki_on_core_phrases_and_heteronyms() {
        let opts = NormalizationOptions::default();
        let chunks = chunk_english_text("Hello world!", false, &opts);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].phonemes, "həlˈO wˈɜɹld!");

        // POS-aware heteronyms (Penn Treebank perceptron tagger)
        let read_chunks =
            chunk_english_text("Please read the report I read yesterday.", false, &opts);
        assert!(read_chunks[0].phonemes.contains("ɹˈid"));
        assert!(read_chunks[0].phonemes.contains("ɹˈɛd"));

        let rec_chunks = chunk_english_text("They record a record every week.", false, &opts);
        assert!(rec_chunks[0].phonemes.contains("ɹəkˈɔɹd"));
        assert!(rec_chunks[0].phonemes.contains("ɹˈɛkəɹd"));

        // Context-aware "the" before vowel vs consonant
        let chunks3 = chunk_english_text("the apple and the banana", false, &opts);
        assert!(chunks3[0].phonemes.starts_with("ði "));
        assert!(chunks3[0].phonemes.contains("ðə b"));

        // Neural OOV fallback produces valid non-empty Kokoro IPA (never '?')
        let oov = chunk_english_text("Zorbulate Kokoro.", false, &opts);
        assert!(!oov[0].phonemes.is_empty());
        assert!(!oov[0].phonemes.contains('❓'));

        // British dialect
        let gb = chunk_english_text("Good morning, how are you today?", true, &opts);
        assert!(gb[0].phonemes.contains("mˈɔːnɪŋ"));
    }

    #[test]
    fn join_timestamps_computes_monotonic_word_times() {
        let opts = NormalizationOptions::default();
        let chunks = chunk_english_text("Hello world!", false, &opts);
        let ph_len = chunks[0].phonemes.chars().count();
        let pred_dur = vec![4i32; ph_len + 2];
        let ts = join_timestamps(&chunks[0].tokens, &pred_dur);
        assert_eq!(ts.len(), 3); // "Hello", "world", "!"
        assert!(ts[0].start_time >= 0.0);
        assert!(ts[0].end_time > ts[0].start_time);
        assert!(ts[1].start_time >= ts[0].end_time);
    }

    #[test]
    fn oversized_single_token_never_exceeds_max_phonemes() {
        let mut chunks = Vec::new();
        push_chunk(
            &mut chunks,
            vec![MToken {
                text: "huge".to_string(),
                whitespace: true,
                phonemes: "a".repeat(600),
            }],
            MAX_PHONEMES,
        );
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].phonemes.chars().count(), MAX_PHONEMES);
        assert_eq!(chunks[0].tokens[0].phonemes.chars().count(), MAX_PHONEMES);
    }

    #[test]
    fn adversarial_inputs_never_panic_or_exceed_cap() {
        let long_word = "supercalifragilistic".repeat(40);
        let long_para = "Hello world, testing 1 2 3! ".repeat(60);
        let inputs = [
            "",
            "   \n\t\n  ",
            "!!!...???---",
            "🔥🚀✨😀",
            "日本語 مرحبا café naïve e\u{0301}",
            "https://example.com/a_b-c?x=1&y=2. Email a+b@foo.bar.co! 0:00 25:99:99",
            "$999,999,999.99B -€0.5M 99999999999999999999999999 1.2.3.4.5.6 10GB 1ms",
            "MMXXVI SHOUTINGWORD (s) +1 (800) 555-0199 -- 10-20",
            &long_word,
            &long_para,
        ];
        let rich_opts = NormalizationOptions {
            unit_normalization: true,
            remove_emoji: true,
            ..Default::default()
        };
        for opts in [&NormalizationOptions::default(), &rich_opts] {
            for &cap in &[32usize, 180, MAX_PHONEMES] {
                for &text in &inputs {
                    for chunk in chunk_english_text_capped(text, false, opts, cap) {
                        let n = chunk.phonemes.chars().count();
                        assert!(
                            n > 0 && n <= cap,
                            "cap {cap} violated: got {n} for {text:?}"
                        );
                        let ts = join_timestamps(&chunk.tokens, &vec![2; n + 2]);
                        for w in ts.windows(2) {
                            assert!(w[0].start_time <= w[0].end_time);
                            assert!(w[1].start_time >= w[0].start_time);
                        }
                    }
                }
            }
        }
    }
}
