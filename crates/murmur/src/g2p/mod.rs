//! Pure-Rust English G2P pipeline backed by [`loqui_g2p`] (Misaki 0.9.4 lexicons + Penn Treebank
//! POS tagger + embedded pure-Rust neural OOV fallback, zero FFI), paired with Kokoro-FastAPI text
//! normalization, 510-phoneme chunking, and `join_timestamps` word alignment.

pub mod normalize;

use crate::config::MAX_PHONEMES;
use loqui_g2p::{Dialect, G2p, OovFallback};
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
pub struct MToken {
    pub text: String,
    pub whitespace: String,
    pub phonemes: String,
    pub start_ts: Option<f64>,
    pub end_ts: Option<f64>,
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
    if british {
        GB.get_or_init(|| {
            G2p::new(Dialect::British, OovFallback::Neural)
                .expect("initialize embedded British G2P")
        })
    } else {
        US.get_or_init(|| {
            G2p::new(Dialect::American, OovFallback::Neural)
                .expect("initialize embedded American G2P")
        })
    }
}

/// Eagerly parses the embedded G2P lexicon and neural fallback weights so the first HTTP request
/// incurs zero cold-start latency.
pub fn warmup(british: bool) {
    let _ = g2p_for_dialect(british);
}

/// Runs English text normalization + `loqui-g2p` (spaCy tokenizer, Penn Treebank POS tagger,
/// Misaki gold/silver lexicons, inline `[word](/ipa/)` markup, and embedded neural OOV fallback).
pub fn g2p_english(text: &str, british: bool, norm_opts: &NormalizationOptions) -> Vec<MToken> {
    let cleaned = normalize_text(text, norm_opts);
    if cleaned.is_empty() {
        return Vec::new();
    }
    let g2p = g2p_for_dialect(british);
    g2p.tokens(&cleaned)
        .into_iter()
        .map(|tk| {
            // Apply Kokoro v1.0 IPA post-processing (idempotent if already mapped)
            let phonemes = tk.phonemes.replace('ɾ', "T").replace('ʔ', "t");
            MToken {
                text: tk.text,
                whitespace: if tk.whitespace {
                    " ".to_string()
                } else {
                    String::new()
                },
                phonemes,
                start_ts: None,
                end_ts: None,
            }
        })
        .collect()
}

pub fn tokens_to_ps(tokens: &[MToken]) -> String {
    let mut s = String::new();
    for t in tokens {
        s.push_str(&t.phonemes);
        if !t.whitespace.is_empty() {
            s.push(' ');
        }
    }
    s.trim().to_string()
}

pub fn tokens_to_text(tokens: &[MToken]) -> String {
    let mut s = String::new();
    for t in tokens {
        s.push_str(&t.text);
        s.push_str(&t.whitespace);
    }
    s.trim().to_string()
}

fn waterfall_last(tokens: &[MToken], next_count: usize) -> usize {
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
            if next_count.saturating_sub(tokens_to_ps(&tokens[..z]).chars().count()) <= MAX_PHONEMES
            {
                return z;
            }
        }
    }
    tokens.len()
}

/// Splits a stream of `MToken`s into `<= 510`-phoneme chunks, preferring sentence/clause boundaries
/// (mirroring `KPipeline.en_tokenize` and Kokoro-FastAPI's streaming chunk window).
pub fn chunk_english_text(
    text: &str,
    british: bool,
    norm_opts: &NormalizationOptions,
) -> Vec<PhonemeChunk> {
    let mut chunks = Vec::new();
    for para in text.split('\n') {
        let para = para.trim();
        if para.is_empty() {
            continue;
        }
        let tokens = g2p_english(para, british, norm_opts);
        let mut tks: Vec<MToken> = Vec::new();
        let mut pcount = 0usize;

        for t in tokens {
            let mut next_ps = t.phonemes.clone();
            if !t.whitespace.is_empty() {
                next_ps.push(' ');
            }
            let next_pcount = pcount + next_ps.trim_end().chars().count();
            if next_pcount > MAX_PHONEMES && !tks.is_empty() {
                let z = waterfall_last(&tks, next_pcount);
                let head: Vec<MToken> = tks.drain(..z).collect();
                let ps = tokens_to_ps(&head);
                if !ps.is_empty() {
                    chunks.push(PhonemeChunk {
                        graphemes: tokens_to_text(&head),
                        phonemes: ps,
                        tokens: head,
                    });
                }
                pcount = tokens_to_ps(&tks).chars().count();
                if tks.is_empty() {
                    next_ps = next_ps.trim_start().to_string();
                }
            }
            pcount += next_ps.chars().count();
            let is_sentence_end =
                t.phonemes.chars().count() == 1 && "!.?…".contains(t.phonemes.as_str());
            tks.push(t);
            // Flush at sentence boundaries once past ~180 phonemes for low streaming TTFB
            // (matches Kokoro-FastAPI's smart_split target window of 175..250 tokens).
            if is_sentence_end && pcount >= 180 {
                let head: Vec<MToken> = std::mem::take(&mut tks);
                let ps = tokens_to_ps(&head);
                if !ps.is_empty() {
                    chunks.push(PhonemeChunk {
                        graphemes: tokens_to_text(&head),
                        phonemes: ps,
                        tokens: head,
                    });
                }
                pcount = 0;
            }
        }
        if !tks.is_empty() {
            let ps = tokens_to_ps(&tks);
            if !ps.is_empty() {
                let ps_clamped: String = ps.chars().take(MAX_PHONEMES).collect();
                chunks.push(PhonemeChunk {
                    graphemes: tokens_to_text(&tks),
                    phonemes: ps_clamped,
                    tokens: tks,
                });
            }
        }
    }
    chunks
}

/// Exact port of `KPipeline.join_timestamps` (`MAGIC_DIVISOR = 80`).
/// Maps `pred_dur` (`[L]` frames, where 1 frame = 600 samples = 1/40 s) onto `tokens`.
pub fn join_timestamps(tokens: &mut [MToken], pred_dur: &[i32]) -> Vec<WordTimestamp> {
    const MAGIC_DIVISOR: f64 = 80.0;
    if tokens.is_empty() || pred_dur.len() < 3 {
        return Vec::new();
    }
    let mut left: i64 = 2 * (pred_dur[0] as i64 - 3).max(0);
    let mut right: i64 = left;
    let mut i: usize = 1;
    let mut out = Vec::new();

    for t in tokens.iter_mut() {
        if i >= pred_dur.len() - 1 {
            break;
        }
        let ph_len = t.phonemes.chars().count();
        if ph_len == 0 {
            if !t.whitespace.is_empty() {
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
        let space_dur: i64 = if !t.whitespace.is_empty() {
            pred_dur[j] as i64
        } else {
            0
        };
        left = right + (2 * token_dur) + space_dur;
        let end_ts = left as f64 / MAGIC_DIVISOR;
        right = left + space_dur;
        i = j + usize::from(!t.whitespace.is_empty());

        t.start_ts = Some(start_ts);
        t.end_ts = Some(end_ts);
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
        let mut chunks = chunk_english_text("Hello world!", false, &opts);
        let ph_len = chunks[0].phonemes.chars().count();
        let pred_dur = vec![4i32; ph_len + 2];
        let ts = join_timestamps(&mut chunks[0].tokens, &pred_dur);
        assert_eq!(ts.len(), 3); // "Hello", "world", "!"
        assert!(ts[0].start_time >= 0.0);
        assert!(ts[0].end_time > ts[0].start_time);
        assert!(ts[1].start_time >= ts[0].end_time);
    }
}
