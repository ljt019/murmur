//! Pure-Rust English text normalizer (numbers, currency, times, URLs, emails, phone numbers,
//! abbreviations, units, contractions, symbols, and ALL-CAPS), mirroring Kokoro-FastAPI's
//! `EnglishNormalizer` and `NormalizationOptions`.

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

/// Converts an integer (up to quintillions) to English cardinal words.
pub fn int_to_words(n: i64) -> String {
    if n == 0 {
        return "zero".to_string();
    }
    if n < 0 {
        return format!("minus {}", uint_to_words(n.unsigned_abs()));
    }
    uint_to_words(n as u64)
}

pub fn uint_to_words(n: u64) -> String {
    if n == 0 {
        return "zero".to_string();
    }
    const ONES: [&str; 20] = [
        "",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
    ];
    const TENS: [&str; 10] = [
        "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    ];
    const SCALES: [&str; 7] = [
        "",
        "thousand",
        "million",
        "billion",
        "trillion",
        "quadrillion",
        "quintillion",
    ];

    fn under_1000(mut v: u64) -> String {
        let mut parts = Vec::new();
        if v >= 100 {
            parts.push(format!("{} hundred", ONES[(v / 100) as usize]));
            v %= 100;
        }
        if v >= 20 {
            let t = TENS[(v / 10) as usize];
            let o = ONES[(v % 10) as usize];
            if o.is_empty() {
                parts.push(t.to_string());
            } else {
                parts.push(format!("{t} {o}"));
            }
        } else if v > 0 {
            parts.push(ONES[v as usize].to_string());
        }
        parts.join(" ")
    }

    let mut rem = n;
    let mut scale_idx = 0usize;
    let mut groups = Vec::new();
    while rem > 0 {
        let chunk = rem % 1000;
        if chunk > 0 {
            let w = under_1000(chunk);
            if SCALES[scale_idx].is_empty() {
                groups.push(w);
            } else {
                groups.push(format!("{w} {}", SCALES[scale_idx]));
            }
        }
        rem /= 1000;
        scale_idx += 1;
    }
    groups.reverse();
    groups.join(" ")
}

/// Converts a positive integer to English ordinal words (`1 -> first`, `21 -> twenty first`).
pub fn ordinal_to_words(n: u64) -> String {
    let base = uint_to_words(n);
    let mut words: Vec<String> = base.split_whitespace().map(str::to_string).collect();
    if let Some(last) = words.last_mut() {
        let ord = match last.as_str() {
            "one" => "first".to_string(),
            "two" => "second".to_string(),
            "three" => "third".to_string(),
            "five" => "fifth".to_string(),
            "eight" => "eighth".to_string(),
            "nine" => "ninth".to_string(),
            "twelve" => "twelfth".to_string(),
            w if w.ends_with('y') => format!("{}ieth", &w[..w.len() - 1]),
            w => format!("{w}th"),
        };
        *last = ord;
    }
    words.join(" ")
}

/// Converts a 4-digit year (`1999 -> nineteen ninety nine`, `2005 -> two thousand five`,
/// `2026 -> twenty twenty six`).
pub fn year_to_words(year: u64) -> String {
    if (2000..2010).contains(&year) {
        return uint_to_words(year);
    }
    let hi = year / 100;
    let lo = year % 100;
    if lo == 0 {
        return format!("{} hundred", uint_to_words(hi));
    }
    if lo < 10 {
        return format!("{} oh {}", uint_to_words(hi), uint_to_words(lo));
    }
    format!("{} {}", uint_to_words(hi), uint_to_words(lo))
}

fn decimal_str_to_words(s: &str) -> String {
    let (neg, rest) = match s.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, s),
    };
    let clean = rest.replace(',', "");
    let mut out = if neg {
        "minus ".to_string()
    } else {
        String::new()
    };
    if let Some((whole, frac)) = clean.split_once('.') {
        if !whole.is_empty()
            && let Ok(v) = whole.parse::<u64>()
        {
            out.push_str(&uint_to_words(v));
        }
        if !frac.is_empty() {
            if !out.is_empty() && !out.ends_with(' ') {
                out.push(' ');
            }
            out.push_str("point");
            for ch in frac.chars() {
                if let Some(d) = ch.to_digit(10) {
                    out.push(' ');
                    out.push_str(&uint_to_words(d as u64));
                }
            }
        }
    } else if let Ok(v) = clean.parse::<u64>() {
        out.push_str(&uint_to_words(v));
    } else {
        return s.to_string();
    }
    out.trim().to_string()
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

    // Normalize smart quotes / dashes slightly while preserving Kokoro punctuation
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
                let mut rest = caps[2].to_string();
                let prefix = if proto.starts_with("https") {
                    "https "
                } else if proto.starts_with("http") {
                    "http "
                } else {
                    "www "
                };
                rest = rest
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
                            .filter_map(|c| c.to_digit(10).map(|d| uint_to_words(d as u64)))
                            .collect();
                        groups.push(digits.join(" "));
                    }
                }
                groups.join(", ")
            })
            .into_owned();
    }

    // Abbreviations (Dr., Mr., Mrs., Ms.)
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
                let mut parts = vec![uint_to_words(h)];
                if m > 0 && m < 10 {
                    parts.push(format!("oh {}", uint_to_words(m)));
                } else if m >= 10 {
                    parts.push(uint_to_words(m));
                } else if caps.get(3).is_none() && caps.get(4).is_none() {
                    parts.push("o'clock".to_string());
                }
                if let Some(sec_m) = caps.get(3) {
                    let sec: u64 = sec_m.as_str().parse().unwrap_or(0);
                    let sw = if sec == 1 { "second" } else { "seconds" };
                    parts.push(format!("and {} {sw}", uint_to_words(sec)));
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
                            .map(uint_to_words)
                            .unwrap_or_else(|_| p.to_string())
                    })
                    .collect::<Vec<_>>()
                    .join(" point ")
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
                let unit = match &caps[2] {
                    "GB" => {
                        if plural {
                            "gigabytes"
                        } else {
                            "gigabyte"
                        }
                    }
                    "MB" => {
                        if plural {
                            "megabytes"
                        } else {
                            "megabyte"
                        }
                    }
                    "KB" => {
                        if plural {
                            "kilobytes"
                        } else {
                            "kilobyte"
                        }
                    }
                    "TB" => {
                        if plural {
                            "terabytes"
                        } else {
                            "terabyte"
                        }
                    }
                    "GHz" => "gigahertz",
                    "MHz" => "megahertz",
                    "kHz" => "kilohertz",
                    "Hz" => "hertz",
                    "ms" => {
                        if plural {
                            "milliseconds"
                        } else {
                            "millisecond"
                        }
                    }
                    "km" => {
                        if plural {
                            "kilometers"
                        } else {
                            "kilometer"
                        }
                    }
                    "cm" => {
                        if plural {
                            "centimeters"
                        } else {
                            "centimeter"
                        }
                    }
                    "mm" => {
                        if plural {
                            "millimeters"
                        } else {
                            "millimeter"
                        }
                    }
                    "kg" => {
                        if plural {
                            "kilograms"
                        } else {
                            "kilogram"
                        }
                    }
                    "mg" => {
                        if plural {
                            "milligrams"
                        } else {
                            "milligram"
                        }
                    }
                    "mph" => "miles per hour",
                    "kph" => "kilometers per hour",
                    other => other,
                };
                format!("{num} {unit}")
            })
            .into_owned();
    }

    // Currency ($19.99, £5, €100k)
    {
        static MONEY_RE: OnceLock<Regex> = OnceLock::new();
        let re = MONEY_RE.get_or_init(|| {
            Regex::new(r"(-?)([$£€])(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?([kmbKMB])?\b").unwrap()
        });
        s = re
            .replace_all(&s, |caps: &regex::Captures| {
                let neg = !caps[1].is_empty();
                let (bill_s, bill_p, coin_s, coin_p) = match &caps[2] {
                    "$" => ("dollar", "dollars", "cent", "cents"),
                    "£" => ("pound", "pounds", "penny", "pence"),
                    "€" => ("euro", "euros", "cent", "cents"),
                    _ => ("dollar", "dollars", "cent", "cents"),
                };
                let whole_str = caps[3].replace(',', "");
                let Ok(whole) = whole_str.parse::<u64>() else {
                    return caps[0].to_string();
                };
                let mult = caps
                    .get(5)
                    .map(|m| match m.as_str().to_ascii_lowercase().as_str() {
                        "k" => " thousand",
                        "m" => " million",
                        "b" => " billion",
                        _ => "",
                    });
                let sign = if neg { "minus " } else { "" };
                if let Some(mword) = mult {
                    let num_w = if let Some(f) = caps.get(4) {
                        decimal_str_to_words(&format!("{whole_str}.{}", f.as_str()))
                    } else {
                        uint_to_words(whole)
                    };
                    return format!("{sign}{num_w}{mword} {bill_p}");
                }
                if let Some(frac) = caps.get(4) {
                    let fstr = frac.as_str();
                    if fstr.len() <= 2 {
                        let cents: u64 = if fstr.len() == 1 {
                            fstr.parse::<u64>().unwrap_or(0) * 10
                        } else {
                            fstr.parse::<u64>().unwrap_or(0)
                        };
                        let bw = if whole == 1 { bill_s } else { bill_p };
                        let cw = if cents == 1 { coin_s } else { coin_p };
                        if cents == 0 {
                            return format!("{sign}{} {bw}", uint_to_words(whole));
                        }
                        if whole == 0 {
                            return format!("{sign}{} {cw}", uint_to_words(cents));
                        }
                        return format!(
                            "{sign}{} {bw} and {} {cw}",
                            uint_to_words(whole),
                            uint_to_words(cents)
                        );
                    }
                    let num_w = decimal_str_to_words(&format!("{whole_str}.{fstr}"));
                    return format!("{sign}{num_w} {bill_p}");
                }
                let bw = if whole == 1 { bill_s } else { bill_p };
                format!("{sign}{} {bw}", uint_to_words(whole))
            })
            .into_owned();
    }

    // Percentage (e.g. 99.5% -> 99.5 percent)
    {
        static PCT_RE: OnceLock<Regex> = OnceLock::new();
        let re = PCT_RE.get_or_init(|| Regex::new(r"(\d+(?:\.\d+)?)%").unwrap());
        s = re.replace_all(&s, "$1 percent").into_owned();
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
    fn normalizes_numbers_money_and_times() {
        let opts = NormalizationOptions::default();
        assert_eq!(int_to_words(0), "zero");
        assert_eq!(int_to_words(42), "forty two");
        assert_eq!(int_to_words(1024), "one thousand twenty four");
        assert_eq!(ordinal_to_words(23), "twenty third");
        assert_eq!(year_to_words(2026), "twenty twenty six");
        assert_eq!(
            normalize_text("It costs $19.99 at 3:05 pm!", &opts),
            "It costs nineteen dollars and ninety nine cents at three oh five PM!"
        );
    }
}
