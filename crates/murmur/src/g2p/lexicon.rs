//! Embedded Misaki English (US & GB) gold + silver lexicons with morphology (`-s`, `-ed`, `-ing`),
//! special cases, stress adjustment, and number phonemization — 100% pure Rust, zero FFI.

use super::normalize::{int_to_words, ordinal_to_words, uint_to_words, year_to_words};
use flate2::read::ZlibDecoder;
use serde::Deserialize;
use std::collections::HashMap;
use std::io::Read;
use std::sync::OnceLock;

static LEXICON_ZLIB: &[u8] = include_bytes!("../../data/misaki_en.zlib");

const PRIMARY_STRESS: char = 'ˈ';
const SECONDARY_STRESS: char = 'ˌ';
const VOWELS: &str = "AIOQWYaiuæɑɒɔəɛɜɪʊʌᵻ";
const CONSONANTS: &str = "bdfhjklmnpstvwzðŋɡɹɾʃʒʤʧθ";
const US_TAUS: &str = "AIOWYiuæɑəɛɪɹʊʌ";
const NON_QUOTE_PUNCTS: &str = ";:,.!?—…()";

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum LexEntry {
    Simple(String),
    ByTag(HashMap<String, Option<String>>),
}

#[derive(Deserialize)]
struct RawBundle {
    us_gold: HashMap<String, LexEntry>,
    us_silver: HashMap<String, String>,
    gb_gold: HashMap<String, LexEntry>,
    gb_silver: HashMap<String, String>,
}

pub struct Lexicon {
    pub british: bool,
    golds: HashMap<String, LexEntry>,
    silvers: HashMap<String, String>,
}

pub struct EnLexicons {
    pub us: Lexicon,
    pub gb: Lexicon,
}

static GLOBAL_LEXICONS: OnceLock<EnLexicons> = OnceLock::new();

pub fn global_lexicons() -> &'static EnLexicons {
    GLOBAL_LEXICONS.get_or_init(|| {
        let mut decoder = ZlibDecoder::new(LEXICON_ZLIB);
        let mut json_bytes = Vec::with_capacity(11_500_000);
        decoder
            .read_to_end(&mut json_bytes)
            .expect("decompress embedded misaki_en.zlib");
        let raw: RawBundle =
            serde_json::from_slice(&json_bytes).expect("parse embedded misaki_en.zlib JSON");
        EnLexicons {
            us: Lexicon::from_raw(false, raw.us_gold, raw.us_silver),
            gb: Lexicon::from_raw(true, raw.gb_gold, raw.gb_silver),
        }
    })
}

fn capitalize_first(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        None => String::new(),
        Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
    }
}

fn grow_gold(raw: HashMap<String, LexEntry>) -> HashMap<String, LexEntry> {
    let mut out = HashMap::with_capacity(raw.len() * 2);
    for (k, v) in &raw {
        if k.len() < 2 {
            continue;
        }
        let lower = k.to_lowercase();
        let cap = capitalize_first(&lower);
        if k == &lower && k != &cap {
            out.entry(cap).or_insert_with(|| v.clone());
        } else if k == &cap {
            out.entry(lower).or_insert_with(|| v.clone());
        }
    }
    for (k, v) in raw {
        out.insert(k, v);
    }
    out
}

fn grow_silver(raw: HashMap<String, String>) -> HashMap<String, String> {
    let mut out = HashMap::with_capacity(raw.len() * 2);
    for (k, v) in &raw {
        if k.len() < 2 {
            continue;
        }
        let lower = k.to_lowercase();
        let cap = capitalize_first(&lower);
        if k == &lower && k != &cap {
            out.entry(cap).or_insert_with(|| v.clone());
        } else if k == &cap {
            out.entry(lower).or_insert_with(|| v.clone());
        }
    }
    for (k, v) in raw {
        out.insert(k, v);
    }
    out
}

pub fn is_vowel(c: char) -> bool {
    VOWELS.contains(c)
}

pub fn is_consonant(c: char) -> bool {
    CONSONANTS.contains(c)
}

pub fn is_non_quote_punct(c: char) -> bool {
    NON_QUOTE_PUNCTS.contains(c)
}

pub fn apply_stress(ps: &str, stress: Option<f32>) -> String {
    let Some(st) = stress else {
        return ps.to_string();
    };
    if st < -1.0 {
        return ps
            .chars()
            .filter(|&c| c != PRIMARY_STRESS && c != SECONDARY_STRESS)
            .collect();
    }
    if st == -1.0 || ((st == 0.0 || st == -0.5) && ps.contains(PRIMARY_STRESS)) {
        return ps
            .chars()
            .filter(|&c| c != SECONDARY_STRESS)
            .map(|c| {
                if c == PRIMARY_STRESS {
                    SECONDARY_STRESS
                } else {
                    c
                }
            })
            .collect();
    }
    if (st == 0.0 || st == 0.5 || st == 1.0)
        && !ps.contains(PRIMARY_STRESS)
        && !ps.contains(SECONDARY_STRESS)
    {
        if let Some((idx, _)) = ps.char_indices().find(|&(_, c)| is_vowel(c)) {
            let mut out = ps.to_string();
            out.insert(idx, SECONDARY_STRESS);
            return out;
        }
        return ps.to_string();
    }
    if st >= 1.0 && !ps.contains(PRIMARY_STRESS) && ps.contains(SECONDARY_STRESS) {
        return ps.replace(SECONDARY_STRESS, &PRIMARY_STRESS.to_string());
    }
    if st > 1.0 && !ps.contains(PRIMARY_STRESS) && !ps.contains(SECONDARY_STRESS) {
        if let Some((idx, _)) = ps.char_indices().find(|&(_, c)| is_vowel(c)) {
            let mut out = ps.to_string();
            out.insert(idx, PRIMARY_STRESS);
            return out;
        }
        return ps.to_string();
    }
    ps.to_string()
}

#[derive(Debug, Clone, Copy, Default)]
pub struct TokenContext {
    pub future_vowel: Option<bool>,
    pub future_to: bool,
}

impl Lexicon {
    fn from_raw(
        british: bool,
        raw_gold: HashMap<String, LexEntry>,
        raw_silver: HashMap<String, String>,
    ) -> Self {
        Self {
            british,
            golds: grow_gold(raw_gold),
            silvers: grow_silver(raw_silver),
        }
    }

    fn get_nnp(&self, word: &str) -> Option<String> {
        let mut combined = String::new();
        for ch in word.chars().filter(|c| c.is_ascii_alphabetic()) {
            let key = ch.to_ascii_uppercase().to_string();
            let entry = self.golds.get(&key)?;
            let p = match entry {
                LexEntry::Simple(s) => s.as_str(),
                LexEntry::ByTag(m) => m.get("DEFAULT").and_then(|v| v.as_deref())?,
            };
            combined.push_str(p);
        }
        if combined.is_empty() {
            return None;
        }
        let s = apply_stress(&combined, Some(0.0));
        if let Some(pos) = s.rfind(SECONDARY_STRESS) {
            let mut out = String::with_capacity(s.len());
            out.push_str(&s[..pos]);
            out.push(PRIMARY_STRESS);
            out.push_str(&s[pos + SECONDARY_STRESS.len_utf8()..]);
            Some(out)
        } else {
            Some(s)
        }
    }

    fn resolve_entry(&self, entry: &LexEntry, tag: &str, ctx: TokenContext) -> Option<String> {
        match entry {
            LexEntry::Simple(s) => Some(s.clone()),
            LexEntry::ByTag(map) => {
                if ctx.future_vowel.is_none()
                    && let Some(v) = map.get("None")
                {
                    return v.clone();
                }
                if let Some(v) = map.get(tag) {
                    return v.clone();
                }
                let parent = parent_tag(tag);
                if let Some(v) = map.get(parent) {
                    return v.clone();
                }
                map.get("DEFAULT").cloned().flatten()
            }
        }
    }

    pub fn is_known(&self, word: &str) -> bool {
        if self.golds.contains_key(word) || self.silvers.contains_key(word) {
            return true;
        }
        if word.is_empty()
            || !word
                .chars()
                .all(|c| c.is_ascii_alphabetic() || c == '\'' || c == '-')
        {
            return false;
        }
        if word.len() == 1 {
            return true;
        }
        if word == word.to_ascii_uppercase() && self.golds.contains_key(&word.to_ascii_lowercase())
        {
            return true;
        }
        false
    }

    pub fn lookup(
        &self,
        raw_word: &str,
        tag: &str,
        stress: Option<f32>,
        ctx: TokenContext,
    ) -> Option<String> {
        let mut word = raw_word.to_string();
        let mut is_nnp = false;
        if word == word.to_ascii_uppercase() && !self.golds.contains_key(&word) {
            word = word.to_ascii_lowercase();
            is_nnp = tag == "NNP";
        }
        let mut ps = self
            .golds
            .get(&word)
            .and_then(|e| self.resolve_entry(e, tag, ctx));
        if ps.is_none() && !is_nnp {
            ps = self.silvers.get(&word).cloned();
        }
        if (ps.is_none() || (is_nnp && !ps.as_deref().unwrap_or("").contains(PRIMARY_STRESS)))
            && let Some(spelled) = self.get_nnp(&word)
        {
            return Some(spelled);
        }
        ps.map(|p| apply_stress(&p, stress))
    }

    fn get_special_case(
        &self,
        word: &str,
        tag: &str,
        stress: Option<f32>,
        ctx: TokenContext,
    ) -> Option<String> {
        match word {
            "a" | "A" => Some(if tag == "DT" || word == "a" {
                "ɐ".to_string()
            } else {
                "ˈA".to_string()
            }),
            "am" | "Am" | "AM" => {
                if tag.starts_with("NN") || word == "AM" {
                    self.get_nnp(word)
                } else if ctx.future_vowel.is_none()
                    || word != "am"
                    || stress.is_some_and(|s| s > 0.0)
                {
                    self.golds
                        .get("am")
                        .and_then(|e| self.resolve_entry(e, tag, ctx))
                } else {
                    Some("ɐm".to_string())
                }
            }
            "an" | "An" | "AN" => {
                if word == "AN" && tag.starts_with("NN") {
                    self.get_nnp(word)
                } else {
                    Some("ɐn".to_string())
                }
            }
            "I" => Some(format!("{SECONDARY_STRESS}I")),
            "to" | "To" => match ctx.future_vowel {
                None => self
                    .golds
                    .get("to")
                    .and_then(|e| self.resolve_entry(e, tag, ctx)),
                Some(false) => Some("tə".to_string()),
                Some(true) => Some("tʊ".to_string()),
            },
            "in" | "In" => {
                let st = if ctx.future_vowel.is_none() {
                    PRIMARY_STRESS.to_string()
                } else {
                    String::new()
                };
                Some(format!("{st}ɪn"))
            }
            "the" | "The" | "THE" => Some(if ctx.future_vowel == Some(true) {
                "ði".to_string()
            } else {
                "ðə".to_string()
            }),
            "used" | "Used" | "USED" => {
                if ctx.future_to {
                    self.golds
                        .get("used")
                        .and_then(|e| self.resolve_entry(e, "VBD", ctx))
                } else {
                    self.golds
                        .get("used")
                        .and_then(|e| self.resolve_entry(e, "DEFAULT", ctx))
                }
            }
            "vs" | "vs." | "VS" | "VS." => self.lookup("versus", "", None, ctx),
            _ => {
                let stripped = word.trim_matches('.');
                if stripped.contains('.')
                    && stripped
                        .chars()
                        .all(|c| c.is_ascii_alphabetic() || c == '.')
                    && stripped.split('.').map(str::len).max().unwrap_or(0) < 3
                {
                    return self.get_nnp(word);
                }
                None
            }
        }
    }

    fn suffix_s(&self, stem: &str) -> Option<String> {
        let last = stem.chars().last()?;
        if "ptkfθ".contains(last) {
            Some(format!("{stem}s"))
        } else if "szʃʒʧʤ".contains(last) {
            let v = if self.british { 'ɪ' } else { 'ᵻ' };
            Some(format!("{stem}{v}z"))
        } else {
            Some(format!("{stem}z"))
        }
    }

    fn stem_s(
        &self,
        word: &str,
        tag: &str,
        stress: Option<f32>,
        ctx: TokenContext,
    ) -> Option<String> {
        if word.len() < 3 || !word.ends_with('s') {
            return None;
        }
        let stem = if !word.ends_with("ss") && self.is_known(&word[..word.len() - 1]) {
            word[..word.len() - 1].to_string()
        } else if (word.ends_with("'s")
            || (word.len() > 4 && word.ends_with("es") && !word.ends_with("ies")))
            && self.is_known(&word[..word.len() - 2])
        {
            word[..word.len() - 2].to_string()
        } else if word.len() > 4
            && word.ends_with("ies")
            && self.is_known(&format!("{}y", &word[..word.len() - 3]))
        {
            format!("{}y", &word[..word.len() - 3])
        } else {
            return None;
        };
        let p = self.lookup(&stem, tag, stress, ctx)?;
        self.suffix_s(&p)
    }

    fn suffix_ed(&self, stem: &str) -> Option<String> {
        let chars: Vec<char> = stem.chars().collect();
        let last = *chars.last()?;
        if "pkfθʃsʧ".contains(last) {
            Some(format!("{stem}t"))
        } else if last == 'd' {
            let v = if self.british { 'ɪ' } else { 'ᵻ' };
            Some(format!("{stem}{v}d"))
        } else if last != 't' {
            Some(format!("{stem}d"))
        } else if self.british || chars.len() < 2 {
            Some(format!("{stem}ɪd"))
        } else if US_TAUS.contains(chars[chars.len() - 2]) {
            let prefix: String = chars[..chars.len() - 1].iter().collect();
            Some(format!("{prefix}ɾᵻd"))
        } else {
            Some(format!("{stem}ᵻd"))
        }
    }

    fn stem_ed(
        &self,
        word: &str,
        tag: &str,
        stress: Option<f32>,
        ctx: TokenContext,
    ) -> Option<String> {
        if word.len() < 4 || !word.ends_with('d') {
            return None;
        }
        let stem = if !word.ends_with("dd") && self.is_known(&word[..word.len() - 1]) {
            &word[..word.len() - 1]
        } else if word.len() > 4
            && word.ends_with("ed")
            && !word.ends_with("eed")
            && self.is_known(&word[..word.len() - 2])
        {
            &word[..word.len() - 2]
        } else {
            return None;
        };
        let p = self.lookup(stem, tag, stress, ctx)?;
        self.suffix_ed(&p)
    }

    fn suffix_ing(&self, stem: &str) -> Option<String> {
        let chars: Vec<char> = stem.chars().collect();
        let last = *chars.last()?;
        if self.british {
            if last == 'ə' || last == 'ː' {
                return None;
            }
        } else if chars.len() > 1 && last == 't' && US_TAUS.contains(chars[chars.len() - 2]) {
            let prefix: String = chars[..chars.len() - 1].iter().collect();
            return Some(format!("{prefix}ɾɪŋ"));
        }
        Some(format!("{stem}ɪŋ"))
    }

    fn stem_ing(
        &self,
        word: &str,
        tag: &str,
        stress: Option<f32>,
        ctx: TokenContext,
    ) -> Option<String> {
        if word.len() < 5 || !word.ends_with("ing") {
            return None;
        }
        let base = &word[..word.len() - 3];
        let stem = if word.len() > 5 && self.is_known(base) {
            base.to_string()
        } else if self.is_known(&format!("{base}e")) {
            format!("{base}e")
        } else if word.len() > 5 && base.len() >= 2 {
            let bs = base.as_bytes();
            let doubled = bs[bs.len() - 1] == bs[bs.len() - 2]
                || (bs.len() >= 2 && &bs[bs.len() - 2..] == b"ck");
            if doubled && self.is_known(&base[..base.len() - 1]) {
                base[..base.len() - 1].to_string()
            } else {
                return None;
            }
        } else {
            return None;
        };
        let p = self.lookup(&stem, tag, stress, ctx)?;
        self.suffix_ing(&p)
    }

    /// Looks up a single word or number in the lexicon (returns `None` if OOV -> caller runs fallback).
    pub fn get_word(
        &self,
        raw_word: &str,
        tag: &str,
        explicit_stress: Option<f32>,
        ctx: TokenContext,
    ) -> Option<String> {
        let word = raw_word.replace(['\u{2018}', '\u{2019}'], "'");
        let cap_stress = if word == word.to_lowercase() {
            None
        } else if word == word.to_uppercase() {
            Some(2.0)
        } else {
            Some(0.5)
        };
        let stress = explicit_stress.or(cap_stress);

        if let Some(p) = self.get_special_case(&word, tag, stress, ctx) {
            return Some(apply_stress(&p, explicit_stress));
        }

        // Numeric token (cardinal, ordinal, year, decimal)
        if let Some(num_ps) = self.try_number(&word) {
            return Some(apply_stress(&num_ps, explicit_stress));
        }

        let wl = word.to_lowercase();
        let query = if word.len() > 1
            && word != wl
            && !self.golds.contains_key(&word)
            && !self.silvers.contains_key(&word)
            && (word == word.to_uppercase() || word[1..].chars().all(|c| !c.is_uppercase()))
            && (self.golds.contains_key(&wl)
                || self.silvers.contains_key(&wl)
                || self.stem_s(&wl, tag, stress, ctx).is_some()
                || self.stem_ed(&wl, tag, stress, ctx).is_some()
                || self.stem_ing(&wl, tag, stress, ctx).is_some())
        {
            wl.as_str()
        } else {
            word.as_str()
        };

        if self.is_known(query)
            && let Some(p) = self.lookup(query, tag, stress, ctx)
        {
            return Some(apply_stress(&p, explicit_stress));
        }
        if let Some(stem) = query.strip_suffix("s'")
            && self.is_known(&format!("{stem}'s"))
            && let Some(p) = self.lookup(&format!("{stem}'s"), tag, stress, ctx)
        {
            return Some(apply_stress(&p, explicit_stress));
        }
        if let Some(stem) = query.strip_suffix('\'')
            && self.is_known(stem)
            && let Some(p) = self.lookup(stem, tag, stress, ctx)
        {
            return Some(apply_stress(&p, explicit_stress));
        }
        if let Some(p) = self.stem_s(query, tag, stress, ctx) {
            return Some(apply_stress(&p, explicit_stress));
        }
        if let Some(p) = self.stem_ed(query, tag, stress, ctx) {
            return Some(apply_stress(&p, explicit_stress));
        }
        if let Some(p) = self.stem_ing(query, tag, Some(stress.unwrap_or(0.5)), ctx) {
            return Some(apply_stress(&p, explicit_stress));
        }
        None
    }

    fn try_number(&self, raw: &str) -> Option<String> {
        if !raw.chars().any(|c| c.is_ascii_digit()) {
            return None;
        }
        let lower = raw.to_ascii_lowercase();
        let (core, ord_suffix) = if let Some(s) = lower.strip_suffix("st") {
            (s, true)
        } else if let Some(s) = lower.strip_suffix("nd") {
            (s, true)
        } else if let Some(s) = lower.strip_suffix("rd") {
            (s, true)
        } else if let Some(s) = lower.strip_suffix("th") {
            (s, true)
        } else {
            (lower.as_str(), false)
        };
        let clean = core.replace(',', "");
        let words_str = if ord_suffix {
            let n: u64 = clean.parse().ok()?;
            ordinal_to_words(n)
        } else if let Ok(n) = clean.parse::<i64>() {
            if !core.contains(',') && (1600..=2099).contains(&n) {
                year_to_words(n as u64)
            } else {
                int_to_words(n)
            }
        } else if let Some((whole, frac)) = clean.split_once('.') {
            if !whole.chars().all(|c| c.is_ascii_digit() || c == '-')
                || !frac.chars().all(|c| c.is_ascii_digit())
            {
                return None;
            }
            let mut parts = Vec::new();
            if !whole.is_empty()
                && let Ok(w) = whole.parse::<i64>()
            {
                parts.push(int_to_words(w));
            }
            parts.push("point".to_string());
            for ch in frac.chars() {
                if let Some(d) = ch.to_digit(10) {
                    parts.push(uint_to_words(d as u64));
                }
            }
            parts.join(" ")
        } else {
            return None;
        };

        let mut ph_parts = Vec::new();
        for w in words_str.split_whitespace() {
            if let Some(p) = self.lookup(w, "", None, TokenContext::default()) {
                ph_parts.push(p);
            }
        }
        if ph_parts.is_empty() {
            None
        } else {
            Some(ph_parts.join(" "))
        }
    }
}

fn parent_tag(tag: &str) -> &str {
    if tag.starts_with("VB") {
        "VERB"
    } else if tag.starts_with("NN") {
        "NOUN"
    } else if tag.starts_with("ADV") || tag.starts_with("RB") {
        "ADV"
    } else if tag.starts_with("ADJ") || tag.starts_with("JJ") {
        "ADJ"
    } else {
        tag
    }
}
