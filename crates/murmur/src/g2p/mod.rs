//! Pure-Rust English G2P pipeline, waterfall chunking (`<= 510` phonemes), and exact
//! `KPipeline.join_timestamps` word-level timestamp alignment.

pub mod fallback;
pub mod lexicon;
pub mod normalize;

use crate::config::MAX_PHONEMES;
use fallback::fallback_g2p;
use lexicon::{
    Lexicon, TokenContext, apply_stress, global_lexicons, is_consonant, is_non_quote_punct,
    is_vowel,
};
pub use normalize::{NormalizationOptions, normalize_text};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;
use unicode_normalization::UnicodeNormalization;

const PUNCTS: &str = ";:,.!?—…\"“”()";

#[derive(Debug, Clone)]
pub struct MToken {
    pub text: String,
    pub whitespace: String,
    pub phonemes: String,
    pub start_ts: Option<f64>,
    pub end_ts: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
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

/// Converts English text to token-aligned Kokoro v1.0 IPA phonemes (pure Rust, zero FFI).
/// Supports inline `[word](/phonemes/)` and `[word](+2)` stress overrides from `misaki`.
pub fn g2p_english(text: &str, british: bool, norm_opts: &NormalizationOptions) -> Vec<MToken> {
    let lexicons = global_lexicons();
    let lex = if british { &lexicons.gb } else { &lexicons.us };
    let normalized = normalize_text(text, norm_opts);
    let nfkc: String = normalized.nfkc().collect();

    // Parse inline [word](/ipa/) or [word](stress) overrides + tokenize into words & punctuation
    let mut raw_tokens = tokenize_with_overrides(&nfkc);

    // Lightweight context-aware POS hints for common heteronyms
    let tags = infer_simple_tags(&raw_tokens);

    // Walk backward to maintain TokenContext (future_vowel, future_to) just like misaki/en.py!
    let mut ctx = TokenContext::default();
    for i in (0..raw_tokens.len()).rev() {
        let rt = &mut raw_tokens[i];
        if rt.override_phonemes.is_none() {
            let ps = phonemize_token(lex, &rt.text, tags[i], rt.override_stress, ctx, british);
            rt.phonemes = ps;
        } else {
            rt.phonemes = rt.override_phonemes.clone().unwrap_or_default();
        }
        // Kokoro v1.0 phoneme post-processing (misaki/en.py line 736)
        rt.phonemes = rt.phonemes.replace('ɾ', "T").replace('ʔ', "t");

        // Update context for the previous token
        let mut vowel = ctx.future_vowel;
        for c in rt.phonemes.chars() {
            if is_non_quote_punct(c) {
                vowel = None;
                break;
            }
            if is_vowel(c) {
                vowel = Some(true);
                break;
            }
            if is_consonant(c) {
                vowel = Some(false);
                break;
            }
        }
        let future_to = matches!(rt.text.as_str(), "to" | "To" | "TO");
        ctx = TokenContext {
            future_vowel: vowel,
            future_to,
        };
    }

    raw_tokens
        .into_iter()
        .map(|rt| MToken {
            text: rt.text,
            whitespace: rt.whitespace,
            phonemes: rt.phonemes,
            start_ts: None,
            end_ts: None,
        })
        .collect()
}

struct RawToken {
    text: String,
    whitespace: String,
    override_phonemes: Option<String>,
    override_stress: Option<f32>,
    phonemes: String,
}

fn tokenize_with_overrides(text: &str) -> Vec<RawToken> {
    static LINK_RE: OnceLock<Regex> = OnceLock::new();
    let link_re = LINK_RE.get_or_init(|| Regex::new(r"\[([^\]]+)\]\(([^)]*)\)").unwrap());

    let mut out = Vec::new();
    let mut last = 0usize;
    for m in link_re.find_iter(text) {
        if m.start() > last {
            push_plain_tokens(&text[last..m.start()], &mut out);
        }
        let caps = link_re.captures(m.as_str()).unwrap();
        let word = caps[1].to_string();
        let spec = caps[2].trim();
        let (ov_ph, ov_st) = if spec.starts_with('/') && spec.ends_with('/') && spec.len() >= 2 {
            (Some(spec[1..spec.len() - 1].to_string()), None)
        } else if let Ok(st) = spec.parse::<f32>() {
            (None, Some(st))
        } else {
            (None, None)
        };
        let ws = if text[m.end()..].starts_with(char::is_whitespace) {
            " ".to_string()
        } else {
            String::new()
        };
        out.push(RawToken {
            text: word,
            whitespace: ws,
            override_phonemes: ov_ph,
            override_stress: ov_st,
            phonemes: String::new(),
        });
        last = m.end();
    }
    if last < text.len() {
        push_plain_tokens(&text[last..], &mut out);
    }
    out
}

fn push_plain_tokens(slice: &str, out: &mut Vec<RawToken>) {
    // Match words (including contractions & hyphenated compounds), numbers, or single punctuation
    static TOK_RE: OnceLock<Regex> = OnceLock::new();
    let tok_re = TOK_RE.get_or_init(|| {
        Regex::new(r"([A-Za-z]+(?:['’][A-Za-z]+)*|\d+(?:[.,]\d+)*(?:st|nd|rd|th)?|[;:,.!?—…\(\)“”\x22]|[^\sA-Za-z0-9;:,.!?—…\(\)“”\x22]+)(\s*)").unwrap()
    });
    for caps in tok_re.captures_iter(slice) {
        let word = caps[1].to_string();
        let ws = if caps[2].is_empty() {
            String::new()
        } else {
            " ".to_string()
        };
        out.push(RawToken {
            text: word,
            whitespace: ws,
            override_phonemes: None,
            override_stress: None,
            phonemes: String::new(),
        });
    }
}

fn infer_simple_tags(tokens: &[RawToken]) -> Vec<&'static str> {
    let mut tags = vec!["DEFAULT"; tokens.len()];
    for i in 0..tokens.len() {
        let cur = tokens[i].text.to_ascii_lowercase();
        let prev = if i > 0 {
            tokens[i - 1].text.to_ascii_lowercase()
        } else {
            String::new()
        };
        if matches!(cur.as_str(), "a" | "an" | "the") {
            tags[i] = "DT";
        } else if cur == "i" && tokens[i].text == "I" {
            tags[i] = "PRP";
        } else if matches!(
            prev.as_str(),
            "to" | "will"
                | "would"
                | "can"
                | "could"
                | "should"
                | "may"
                | "might"
                | "must"
                | "do"
                | "did"
                | "does"
                | "don't"
                | "didn't"
        ) {
            tags[i] = "VERB";
        } else if matches!(
            prev.as_str(),
            "a" | "an"
                | "the"
                | "this"
                | "that"
                | "my"
                | "your"
                | "his"
                | "her"
                | "its"
                | "our"
                | "their"
        ) {
            tags[i] = "NOUN";
        } else if matches!(
            prev.as_str(),
            "have" | "has" | "had" | "was" | "were" | "been"
        ) {
            tags[i] = "VBD";
        }
    }
    tags
}

fn phonemize_token(
    lex: &Lexicon,
    text: &str,
    tag: &str,
    stress: Option<f32>,
    ctx: TokenContext,
    british: bool,
) -> String {
    // Pure punctuation
    if text.chars().all(|c| !c.is_alphanumeric()) {
        if text == "-" || text == "–" {
            return "—".to_string();
        }
        return text.chars().filter(|&c| PUNCTS.contains(c)).collect();
    }

    // Direct lookup (handles lexicon, morphology, numbers, special cases)
    if let Some(p) = lex.get_word(text, tag, stress, ctx) {
        return p;
    }

    // Split hyphenated or camelCase sub-words if present
    if text.contains('-') || text.contains('_') {
        let parts: Vec<String> = text
            .split(['-', '_'])
            .filter(|s| !s.is_empty())
            .map(|sub| {
                lex.get_word(sub, tag, None, ctx)
                    .unwrap_or_else(|| fallback_g2p(sub, british))
            })
            .filter(|s| !s.is_empty())
            .collect();
        if !parts.is_empty() {
            return apply_stress(&parts.join(" "), stress);
        }
    }

    // Rule-based pure-Rust English fallback (zero FFI)
    let fb = fallback_g2p(text, british);
    apply_stress(&fb, stress)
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
/// (exact mirror of `KPipeline.en_tokenize`). Also splits paragraphs on newlines first.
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
                // Hard safety clamp at 510 chars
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
    fn g2p_matches_misaki_on_core_phrases() {
        let opts = NormalizationOptions::default();
        let chunks = chunk_english_text("Hello world!", false, &opts);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].phonemes, "həlˈO wˈɜɹld!");

        let chunks2 =
            chunk_english_text("The quick brown fox jumps over the lazy dog.", false, &opts);
        assert_eq!(chunks2.len(), 1);
        assert!(chunks2[0].phonemes.contains("kwˈɪk"));
        assert!(chunks2[0].phonemes.contains("fˈɑks"));

        // Context-aware "the" before vowel vs consonant
        let chunks3 = chunk_english_text("the apple and the banana", false, &opts);
        assert!(chunks3[0].phonemes.starts_with("ði "));
        assert!(chunks3[0].phonemes.contains("ðə b"));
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
