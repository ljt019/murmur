//! Pure-Rust rule-based English grapheme-to-phoneme fallback for OOV words (zero FFI).
//!
//! Emits Kokoro's exact IPA symbol set (`US_VOCAB` / `GB_VOCAB`) so neologisms, brand names,
//! usernames, and technical terms not found in the 183k-entry Misaki lexicon are still pronounced
//! cleanly and naturally.

/// Converts an ASCII English word into Kokoro IPA phonemes (with primary stress on the first vowel).
pub fn fallback_g2p(word: &str, british: bool) -> String {
    let lower: String = word
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if lower.is_empty() {
        return String::new();
    }
    let b = lower.as_bytes();
    let n = b.len();
    let mut out = String::with_capacity(n * 2);
    let mut i = 0usize;

    let is_vowel = |c: u8| matches!(c, b'a' | b'e' | b'i' | b'o' | b'u' | b'y');
    let is_front = |c: u8| matches!(c, b'e' | b'i' | b'y');

    while i < n {
        let rem = &lower[i..];

        // Multi-letter suffixes / digraphs / trigraphs (longest match first)
        if rem == "tion" || rem == "sion" {
            out.push_str("ʃən");
            i += 4;
            continue;
        }
        if rem == "cious" || rem == "tious" {
            out.push_str("ʃəs");
            i += 5;
            continue;
        }
        if rem == "ough" {
            out.push_str(if british { "əʊ" } else { "O" });
            i += 4;
            continue;
        }
        if rem.starts_with("igh") {
            out.push('I');
            i += 3;
            continue;
        }
        if rem.starts_with("tch") {
            out.push('ʧ');
            i += 3;
            continue;
        }
        if rem.starts_with("dge") {
            out.push('ʤ');
            i += 3;
            continue;
        }
        if rem.starts_with("sch") {
            out.push_str("sk");
            i += 3;
            continue;
        }
        if rem.starts_with("thr") {
            out.push_str("θɹ");
            i += 3;
            continue;
        }
        if rem == "ing" && i > 0 {
            out.push_str("ɪŋ");
            i += 3;
            continue;
        }
        if rem == "ble" && i > 0 {
            out.push_str("bəl");
            i += 3;
            continue;
        }
        if rem == "tle" && i > 0 {
            out.push_str("təl");
            i += 3;
            continue;
        }
        if rem == "ple" && i > 0 {
            out.push_str("pəl");
            i += 3;
            continue;
        }
        if rem == "ous" && i > 1 {
            out.push_str("əs");
            i += 3;
            continue;
        }

        // Digraphs
        if i + 1 < n {
            let pair = &lower[i..i + 2];
            let matched = match pair {
                "sh" => Some("ʃ"),
                "ch" => Some("ʧ"),
                "th" => Some(
                    if i == 0
                        && n <= 4
                        && matches!(
                            lower.as_str(),
                            "the" | "this" | "that" | "them" | "they" | "then" | "than"
                        )
                    {
                        "ð"
                    } else {
                        "θ"
                    },
                ),
                "ph" => Some("f"),
                "wh" => Some("w"),
                "ng" => Some("ŋ"),
                "ck" => Some("k"),
                "kn" if i == 0 => Some("n"),
                "wr" if i == 0 => Some("ɹ"),
                "gh" if i == 0 => Some("ɡ"),
                "gh" => Some(""),
                "qu" => Some("kw"),
                "ee" | "ea" => Some("i"),
                "oo" => Some("u"),
                "ai" | "ay" => Some("A"),
                "oi" | "oy" => Some("Y"),
                "ou" | "ow" => Some("W"),
                "au" | "aw" => Some("ɔ"),
                "oa" => Some(if british { "Q" } else { "O" }),
                "ei" | "ey" => Some("A"),
                "ie" => Some("i"),
                "ue" | "ew" => Some("u"),
                "er" | "ir" | "ur" => Some(if british { "ɜː" } else { "ɜɹ" }),
                "ar" => Some(if british { "ɑː" } else { "ɑɹ" }),
                "or" => Some(if british { "ɔː" } else { "ɔɹ" }),
                _ => None,
            };
            if let Some(p) = matched {
                out.push_str(p);
                i += 2;
                continue;
            }
            // Geminate consonants (skip duplicate)
            if b[i] == b[i + 1] && !is_vowel(b[i]) {
                i += 1;
                continue;
            }
        }

        // Silent final 'e' after consonant when an earlier vowel exists
        if b[i] == b'e' && i + 1 == n && i >= 2 && !is_vowel(b[i - 1]) {
            i += 1;
            continue;
        }

        // Magic-e long vowel (V + C + e at end)
        let magic_e = i + 2 < n && i + 3 == n && !is_vowel(b[i + 1]) && b[i + 2] == b'e';

        let p = match b[i] {
            b'a' => {
                if magic_e {
                    "A"
                } else {
                    "æ"
                }
            }
            b'e' => {
                if magic_e {
                    "i"
                } else {
                    "ɛ"
                }
            }
            b'i' => {
                if magic_e {
                    "I"
                } else {
                    "ɪ"
                }
            }
            b'o' => {
                if magic_e {
                    if british { "Q" } else { "O" }
                } else if british {
                    "ɒ"
                } else {
                    "ɑ"
                }
            }
            b'u' => {
                if magic_e {
                    "ju"
                } else {
                    "ʌ"
                }
            }
            b'y' => {
                if i == 0 {
                    "j"
                } else if i + 1 == n {
                    "i"
                } else {
                    "ɪ"
                }
            }
            b'b' => "b",
            b'c' => {
                if i + 1 < n && is_front(b[i + 1]) {
                    "s"
                } else {
                    "k"
                }
            }
            b'd' => "d",
            b'f' => "f",
            b'g' => {
                if i + 1 < n && is_front(b[i + 1]) {
                    "ʤ"
                } else {
                    "ɡ"
                }
            }
            b'h' => "h",
            b'j' => "ʤ",
            b'k' => "k",
            b'l' => "l",
            b'm' => "m",
            b'n' => "n",
            b'p' => "p",
            b'q' => "k",
            b'r' => "ɹ",
            b's' => "s",
            b't' => "t",
            b'v' => "v",
            b'w' => "w",
            b'x' => "ks",
            b'z' => "z",
            _ => "",
        };
        out.push_str(p);
        i += 1;
    }

    // Place primary stress before the first vowel if none present
    if !out.contains('ˈ') && !out.contains('ˌ') {
        const VOWELS: &str = "AIOQWYaiuæɑɒɔəɛɜɪʊʌᵻ";
        if let Some((idx, _)) = out.char_indices().find(|&(_, c)| VOWELS.contains(c)) {
            out.insert(idx, 'ˈ');
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fallback_produces_valid_kokoro_ipa() {
        let p = fallback_g2p("kokoro", false);
        assert!(!p.is_empty());
        assert!(p.contains('k'));
        let p2 = fallback_g2p("murmur", false);
        assert!(p2.contains('m'));
    }
}
