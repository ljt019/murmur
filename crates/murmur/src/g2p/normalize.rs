//! Pure-Rust English text normalizer for Kokoro-FastAPI extras (URLs, emails, phone numbers,
//! titles, times, version numbers, currency multipliers, units, ranges, ALL-CAPS, symbols, emoji).
//!
//! Standard numbers, decimals, ordinals, years, percentages, and `$`/`£`/`€` currencies are left
//! intact for `loqui-g2p` to read natively with Misaki parity and tight timestamp alignment.

use loqui_g2p::numbers::cardinal;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NormalizationOptions {
    #[serde(default = "default_true")]
    pub normalize: bool,
    #[serde(default)]
    pub unit_normalization: bool,
    #[serde(default = "default_true")]
    pub url_normalization: bool,
    #[serde(default = "default_true")]
    pub email_normalization: bool,
    #[serde(default = "default_true")]
    pub optional_pluralization_normalization: bool,
    #[serde(default = "default_true")]
    pub phone_normalization: bool,
    #[serde(default = "default_true")]
    pub caps_normalization: bool,
    #[serde(default = "default_true")]
    pub replace_remaining_symbols: bool,
    #[serde(default)]
    pub remove_emoji: bool,
}

fn default_true() -> bool {
    true
}

impl Default for NormalizationOptions {
    fn default() -> Self {
        Self {
            normalize: true,
            unit_normalization: false,
            url_normalization: true,
            email_normalization: true,
            optional_pluralization_normalization: true,
            phone_normalization: true,
            caps_normalization: true,
            replace_remaining_symbols: true,
            remove_emoji: false,
        }
    }
}

fn is_roman_numeral(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| matches!(b, b'I' | b'V' | b'X' | b'L' | b'C' | b'D' | b'M'))
}

pub fn normalize_text(text: &str, opts: &NormalizationOptions) -> String {
    if !opts.normalize {
        return text.to_string();
    }
    let mut s = text.to_string();

    if opts.remove_emoji {
        s = s
            .chars()
            .filter(|&c| {
                let cp = c as u32;
                !(0x1F300..=0x1FAFF).contains(&cp) && !(0x2600..=0x27BF).contains(&cp)
            })
            .collect();
    }

    s = s.replace('\u{00a0}', " ");

    if opts.email_normalization {
        static EMAIL_RE: OnceLock<Regex> = OnceLock::new();
        let re = EMAIL_RE.get_or_init(|| {
            Regex::new(r"(?i)\b([a-z0-9._%+-]{1,64})@([a-z0-9.-]{1,253}\.[a-z]{2,})\b").unwrap()
        });
        s = re
            .replace_all(&s, |caps: &regex::Captures| {
                let user = &caps[1];
                let dom = caps[2].replace('.', " dot ");
                format!("{user} at {dom}")
            })
            .into_owned();
    }

    if opts.url_normalization {
        static URL_RE: OnceLock<Regex> = OnceLock::new();
        let re = URL_RE.get_or_init(|| Regex::new(r"(?i)\b(https?://|www\.)([^\s]+)").unwrap());
        s = re
            .replace_all(&s, |caps: &regex::Captures| {
                let proto = caps[1].to_ascii_lowercase();
                let prefix = if proto.starts_with("https") {
                    "https "
                } else if proto.starts_with("http") {
                    "http "
                } else {
                    "www "
                };
                let rest = caps[2]
                    .replace('.', " dot ")
                    .replace('/', " slash ")
                    .replace('-', " dash ")
                    .replace('_', " underscore ")
                    .replace(':', " colon ")
                    .replace('?', " question mark ")
                    .replace('=', " equals ")
                    .replace('&', " and ");
                format!("{prefix}{rest}")
            })
            .into_owned();
    }

    if opts.optional_pluralization_normalization {
        s = s.replace("(s)", "s");
    }

    if opts.phone_normalization {
        static PHONE_RE: OnceLock<Regex> = OnceLock::new();
        let re = PHONE_RE.get_or_init(|| {
            Regex::new(r"(?:\+?(\d{1,2})[ .-]?)?\(?(\d{3})\)?[\s.-](\d{3})[\s.-](\d{4})\b").unwrap()
        });
        s = re
            .replace_all(&s, |caps: &regex::Captures| {
                let mut groups = Vec::new();
                for i in 1..=4 {
                    if let Some(m) = caps.get(i) {
                        let digits: Vec<String> = m
                            .as_str()
                            .chars()
                            .filter_map(|c| c.to_digit(10).map(|d| cardinal(d as u64)))
                            .collect();
                        groups.push(digits.join(" "));
                    }
                }
                groups.join(", ")
            })
            .into_owned();
    }

    // Titles (Dr., Mr., Mrs., Ms.)
    {
        static DR_RE: OnceLock<Regex> = OnceLock::new();
        static MR_RE: OnceLock<Regex> = OnceLock::new();
        static MRS_RE: OnceLock<Regex> = OnceLock::new();
        static MS_RE: OnceLock<Regex> = OnceLock::new();
        s = DR_RE
            .get_or_init(|| Regex::new(r"\bD[Rr]\.\s+([A-Z])").unwrap())
            .replace_all(&s, "Doctor $1")
            .into_owned();
        s = MR_RE
            .get_or_init(|| Regex::new(r"\bMr\.\s+").unwrap())
            .replace_all(&s, "Mister ")
            .into_owned();
        s = MRS_RE
            .get_or_init(|| Regex::new(r"\bMrs\.\s+").unwrap())
            .replace_all(&s, "Missus ")
            .into_owned();
        s = MS_RE
            .get_or_init(|| Regex::new(r"\bMs\.\s+").unwrap())
            .replace_all(&s, "Miss ")
            .into_owned();
    }

    // Times like 3:05 pm, 12:30, 9:00
    {
        static TIME_RE: OnceLock<Regex> = OnceLock::new();
        let re = TIME_RE.get_or_init(|| {
            Regex::new(r"(?i)\b(\d{1,2}):(\d{2})(?::(\d{2}))?(?:\s*(am|pm))?\b").unwrap()
        });
        s = re
            .replace_all(&s, |caps: &regex::Captures| {
                let h: u64 = caps[1].parse().unwrap_or(0);
                let m: u64 = caps[2].parse().unwrap_or(0);
                let mut parts = vec![cardinal(h)];
                if m > 0 && m < 10 {
                    parts.push(format!("oh {}", cardinal(m)));
                } else if m >= 10 {
                    parts.push(cardinal(m));
                } else if caps.get(3).is_none() && caps.get(4).is_none() {
                    parts.push("o'clock".to_string());
                }
                if let Some(sec_m) = caps.get(3) {
                    let sec: u64 = sec_m.as_str().parse().unwrap_or(0);
                    let sw = if sec == 1 { "second" } else { "seconds" };
                    parts.push(format!("and {} {sw}", cardinal(sec)));
                }
                if let Some(ampm) = caps.get(4) {
                    parts.push(ampm.as_str().to_ascii_uppercase());
                }
                parts.join(" ")
            })
            .into_owned();
    }

    // Version numbers (e.g. 2.0.1)
    {
        static VER_RE: OnceLock<Regex> = OnceLock::new();
        let re = VER_RE.get_or_init(|| Regex::new(r"\b(\d+(?:\.\d+){2,})\b").unwrap());
        s = re
            .replace_all(&s, |caps: &regex::Captures| {
                caps[1]
                    .split('.')
                    .map(|p| {
                        p.parse::<u64>()
                            .map(cardinal)
                            .unwrap_or_else(|_| p.to_string())
                    })
                    .collect::<Vec<_>>()
                    .join(" point ")
            })
            .into_owned();
    }

    // Currency multipliers ($100k, €5.5M, £2B); plain currencies ($19.99, £5) are handled by loqui-g2p.
    {
        static MONEY_MULT_RE: OnceLock<Regex> = OnceLock::new();
        let re = MONEY_MULT_RE.get_or_init(|| {
            Regex::new(r"(-?)([$£€])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)([kmbKMB])\b").unwrap()
        });
        s = re
            .replace_all(&s, |caps: &regex::Captures| {
                let sign = if caps[1].is_empty() { "" } else { "minus " };
                let unit = match &caps[2] {
                    "$" => "dollars",
                    "£" => "pounds",
                    "€" => "euros",
                    _ => "dollars",
                };
                let scale = match caps[4].to_ascii_lowercase().as_str() {
                    "k" => "thousand",
                    "m" => "million",
                    "b" => "billion",
                    _ => "",
                };
                format!("{sign}{} {scale} {unit}", &caps[3])
            })
            .into_owned();
    }

    // Optional unit normalization (e.g. 10KB -> 10 kilobytes, 5ms -> 5 milliseconds)
    if opts.unit_normalization {
        static UNIT_RE: OnceLock<Regex> = OnceLock::new();
        let re = UNIT_RE.get_or_init(|| {
            Regex::new(
                r"\b(\d+(?:\.\d+)?)\s*(GB|MB|KB|TB|GHz|MHz|kHz|Hz|ms|km|cm|mm|kg|mg|mph|kph)\b",
            )
            .unwrap()
        });
        s = re
            .replace_all(&s, |caps: &regex::Captures| {
                let num = &caps[1];
                let plural = num != "1";
                let unit = match (&caps[2], plural) {
                    ("GB", true) => "gigabytes",
                    ("GB", false) => "gigabyte",
                    ("MB", true) => "megabytes",
                    ("MB", false) => "megabyte",
                    ("KB", true) => "kilobytes",
                    ("KB", false) => "kilobyte",
                    ("TB", true) => "terabytes",
                    ("TB", false) => "terabyte",
                    ("GHz", _) => "gigahertz",
                    ("MHz", _) => "megahertz",
                    ("kHz", _) => "kilohertz",
                    ("Hz", _) => "hertz",
                    ("ms", true) => "milliseconds",
                    ("ms", false) => "millisecond",
                    ("km", true) => "kilometers",
                    ("km", false) => "kilometer",
                    ("cm", true) => "centimeters",
                    ("cm", false) => "centimeter",
                    ("mm", true) => "millimeters",
                    ("mm", false) => "millimeter",
                    ("kg", true) => "kilograms",
                    ("kg", false) => "kilogram",
                    ("mg", true) => "milligrams",
                    ("mg", false) => "milligram",
                    ("mph", _) => "miles per hour",
                    ("kph", _) => "kilometers per hour",
                    (other, _) => other,
                };
                format!("{num} {unit}")
            })
            .into_owned();
    }

    // Numeric ranges (10-20 -> 10 to 20)
    {
        static RANGE_RE: OnceLock<Regex> = OnceLock::new();
        let re = RANGE_RE.get_or_init(|| Regex::new(r"\b(\d+)-(\d+)\b").unwrap());
        s = re.replace_all(&s, "$1 to $2").into_owned();
    }

    // Double hyphens -> em dash
    {
        static DASH_RE: OnceLock<Regex> = OnceLock::new();
        let re = DASH_RE.get_or_init(|| Regex::new(r"\s?-{2,}\s?").unwrap());
        s = re.replace_all(&s, " — ").into_owned();
    }

    // Long ALL-CAPS words (>= 6 letters, not Roman numerals) -> lowercase so they are spoken as words
    if opts.caps_normalization {
        static CAPS_RE: OnceLock<Regex> = OnceLock::new();
        let re = CAPS_RE.get_or_init(|| Regex::new(r"\b([A-Z]{6,})\b").unwrap());
        s = re
            .replace_all(&s, |caps: &regex::Captures| {
                let w = &caps[1];
                if is_roman_numeral(w) {
                    w.to_string()
                } else {
                    w.to_ascii_lowercase()
                }
            })
            .into_owned();
    }

    if opts.replace_remaining_symbols {
        s = s
            .replace('&', " and ")
            .replace('+', " plus ")
            .replace('@', " at ")
            .replace('%', " percent ");
    }

    // Collapse multiple spaces
    static WS_RE: OnceLock<Regex> = OnceLock::new();
    WS_RE
        .get_or_init(|| Regex::new(r"[ \t]{2,}").unwrap())
        .replace_all(&s, " ")
        .trim()
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_times_urls_titles_and_multipliers() {
        let opts = NormalizationOptions::default();
        assert_eq!(
            normalize_text(
                "Dr. Smith meets at 3:05 pm with a $100k budget ($19.99 fee)!",
                &opts
            ),
            "Doctor Smith meets at three oh five PM with a 100 thousand dollars budget ($19.99 fee)!"
        );
        assert_eq!(
            normalize_text("Email a@b.com or visit https://foo.bar/baz", &opts),
            "Email a at b dot com or visit https foo dot bar slash baz"
        );
    }
}
