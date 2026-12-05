//! Voice pack manager: lazy `.pt` loading, OpenAI voice aliases, and weighted voice blending
//! (`af_heart+af_bella`, `af_bella(2)+af_sky(1)`, `af_heart-am_adam`).

use crate::config::{DEFAULT_REPO_ID, download_hf_file, murmur_cache_dir};
use crate::pt::load_single_tensor;
use anyhow::{Result, bail};
use parking_lot::RwLock;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

pub const VOICE_PACK_ROWS: usize = 510;
pub const STYLE_DIM: usize = 256;
pub const VOICE_PACK_ELEMS: usize = VOICE_PACK_ROWS * STYLE_DIM;

/// `[510, 256]` voice style embedding pack.
#[derive(Clone)]
pub struct VoicePack {
    pub data: Arc<[f32]>,
}

impl VoicePack {
    /// Returns the 256-d style vector for a phoneme string of length `phoneme_len` (`1..=510`),
    /// matching `KPipeline.infer`: `pack[len(ps) - 1]`.
    pub fn style_for_len(&self, phoneme_len: usize) -> &[f32] {
        let idx = phoneme_len.saturating_sub(1).min(VOICE_PACK_ROWS - 1);
        &self.data[idx * STYLE_DIM..(idx + 1) * STYLE_DIM]
    }
}

/// OpenAI voice name aliases matching `Kokoro-FastAPI/api/src/core/openai_mappings.json`.
pub fn map_openai_voice(name: &str) -> &str {
    match name {
        "alloy" => "am_adam",
        "ash" => "af_nicole",
        "coral" => "bf_emma",
        "echo" => "af_bella",
        "fable" => "af_sarah",
        "onyx" => "bm_george",
        "nova" => "bf_isabella",
        "sage" => "am_michael",
        "shimmer" => "af_sky",
        "marin" => "af_heart",
        "cedar" => "am_fenrir",
        "verse" => "am_puck",
        "ballad" => "bm_fable",
        other => other,
    }
}

pub fn is_supported_model_name(model: &str) -> bool {
    matches!(
        model,
        "kokoro" | "kokoro-v1_0" | "kokoro-82m" | "tts-1" | "tts-1-hd" | "gpt-4o-mini-tts"
    )
}

/// Resolves whether to use British English G2P from an optional `lang_code` (supporting `"b"`,
/// `"en-gb"`, `"en_gb"`, `"british"`) or, when omitted, from the leading voice's prefix.
pub fn is_british(lang_code: Option<&str>, voice_expr: &str) -> bool {
    if let Some(raw) = lang_code.map(str::trim).filter(|s| !s.is_empty()) {
        let lower = raw.to_ascii_lowercase();
        return lower == "b"
            || lower == "en-gb"
            || lower == "en_gb"
            || lower == "gb"
            || lower.starts_with("british");
    }
    VoiceManager::default_lang_code(voice_expr) == 'b'
}

fn is_valid_voice_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

pub struct VoiceManager {
    model_dir: Option<PathBuf>,
    cache_dir: PathBuf,
    /// Only base single voices are cached (~54 files max); blends are computed on the fly
    /// (~130k FMAs) so client-supplied blend weights can never grow memory unboundedly.
    cache: RwLock<HashMap<String, VoicePack>>,
    /// Negative cache of unknown voice names (bounded) to avoid hammering HF on bogus names.
    missing: RwLock<HashSet<String>>,
}

impl VoiceManager {
    pub fn new(model_dir: PathBuf) -> Self {
        Self::with_optional_model_dir(Some(model_dir))
    }

    pub fn with_optional_model_dir(model_dir: Option<PathBuf>) -> Self {
        Self {
            model_dir,
            cache_dir: murmur_cache_dir().join("voices"),
            cache: RwLock::new(HashMap::new()),
            missing: RwLock::new(HashSet::new()),
        }
    }

    pub fn list_voices(&self) -> Vec<String> {
        let mut names = Vec::new();
        let mut dirs = vec![self.cache_dir.clone()];
        if let Some(ref md) = self.model_dir {
            dirs.push(md.join("voices"));
        }
        for dir in dirs {
            if let Ok(rd) = fs::read_dir(&dir) {
                for entry in rd.flatten() {
                    let path = entry.path();
                    if path.extension().is_some_and(|e| e == "pt")
                        && let Some(stem) = path.file_stem().and_then(|s| s.to_str())
                    {
                        names.push(stem.to_string());
                    }
                }
            }
        }
        names.sort();
        names.dedup();
        names
    }

    fn resolve_single_path(&self, voice: &str) -> Result<PathBuf> {
        if !is_valid_voice_name(voice) {
            bail!("invalid voice name: {voice:?}");
        }
        if let Some(ref md) = self.model_dir {
            let in_model = md.join("voices").join(format!("{voice}.pt"));
            if in_model.exists() {
                return Ok(in_model);
            }
        }
        let in_cache = self.cache_dir.join(format!("{voice}.pt"));
        if in_cache.exists() {
            return Ok(in_cache);
        }
        if self.missing.read().contains(voice) {
            bail!("unknown voice {voice:?}");
        }
        if let Err(e) = download_hf_file(DEFAULT_REPO_ID, &format!("voices/{voice}.pt"), &in_cache)
        {
            let msg = e.to_string();
            if msg.contains("HTTP 404") || msg.contains("404") {
                let mut m = self.missing.write();
                if m.len() < 4096 {
                    m.insert(voice.to_string());
                }
            }
            return Err(e);
        }
        Ok(in_cache)
    }

    fn load_single(&self, resolved_name: &str) -> Result<VoicePack> {
        if let Some(pack) = self.cache.read().get(resolved_name) {
            return Ok(pack.clone());
        }
        let path = self.resolve_single_path(resolved_name)?;
        let t = load_single_tensor(&path)?;
        if t.data.len() != VOICE_PACK_ELEMS {
            bail!(
                "voice {} has unexpected shape {:?} (expected [{VOICE_PACK_ROWS}, 1, {STYLE_DIM}])",
                path.display(),
                t.shape
            );
        }
        let pack = VoicePack {
            data: Arc::from(t.data),
        };
        self.cache
            .write()
            .insert(resolved_name.to_string(), pack.clone());
        Ok(pack)
    }

    /// Parses and resolves a single voice or weighted blend expression such as:
    /// - `"af_heart"`
    /// - `"af_bella+af_sky"` (equal average)
    /// - `"af_bella(2)+af_sky(1)"` (normalized weighted sum)
    /// - `"af_heart-am_adam"` (normalized weighted difference)
    /// - `"af_bella,af_jessica"` (comma-separated average, matching `KPipeline.load_voice`)
    pub fn get(&self, expr: &str) -> Result<(String, VoicePack)> {
        let cleaned: String = expr.chars().filter(|c| !c.is_whitespace()).collect();
        if cleaned.is_empty() {
            bail!("voice name cannot be empty");
        }
        let normalized = cleaned.replace(',', "+");
        let terms = parse_voice_expr(&normalized)?;
        if terms.len() == 1 && terms[0].sign > 0.0 {
            let resolved_name = map_openai_voice(&terms[0].name).to_string();
            let pack = self.load_single(&resolved_name)?;
            return Ok((resolved_name, pack));
        }

        let total_w: f32 = terms.iter().map(|t| t.weight).sum();
        if total_w <= 0.0 {
            bail!("voice expression has non-positive total weight: {expr:?}");
        }
        let mut combined = vec![0.0f32; VOICE_PACK_ELEMS];
        let mut canonical_parts = Vec::with_capacity(terms.len());
        for (i, term) in terms.iter().enumerate() {
            let resolved_name = map_openai_voice(&term.name);
            let pack = self.load_single(resolved_name)?;
            let scale = term.sign * (term.weight / total_w);
            for (dst, &src) in combined.iter_mut().zip(pack.data.iter()) {
                *dst += src * scale;
            }
            let op = if i == 0 {
                ""
            } else if term.sign >= 0.0 {
                "+"
            } else {
                "-"
            };
            canonical_parts.push(format!("{op}{resolved_name}({})", term.weight));
        }

        Ok((
            canonical_parts.concat(),
            VoicePack {
                data: Arc::from(combined),
            },
        ))
    }

    /// Infers default language code (`'a'` US English, `'b'` British English, etc.) from voice name.
    pub fn default_lang_code(voice_expr: &str) -> char {
        let first = voice_expr
            .trim()
            .split(['+', '-', ',', '('])
            .next()
            .unwrap_or("af_heart");
        let mapped = map_openai_voice(first);
        mapped.chars().next().unwrap_or('a').to_ascii_lowercase()
    }
}

struct VoiceTerm {
    sign: f32,
    name: String,
    weight: f32,
}

fn parse_voice_expr(expr: &str) -> Result<Vec<VoiceTerm>> {
    let mut terms = Vec::new();
    let mut sign = 1.0f32;
    let mut cur = String::new();

    let flush = |cur: &mut String, sign: f32, terms: &mut Vec<VoiceTerm>| -> Result<()> {
        if cur.is_empty() {
            bail!("empty item in voice combination {expr:?}");
        }
        let (name, weight) = if let Some(lp) = cur.find('(') {
            let Some(rp) = cur.strip_suffix(')') else {
                bail!("malformed voice weight in {cur:?}");
            };
            let w_str = &rp[lp + 1..];
            let w: f32 = w_str
                .parse()
                .map_err(|_| anyhow::anyhow!("invalid voice weight {w_str:?}"))?;
            if !w.is_finite() || w <= 0.0 {
                bail!("voice weight must be positive, got {w}");
            }
            (cur[..lp].to_string(), w)
        } else {
            (cur.clone(), 1.0f32)
        };
        if name.is_empty() {
            bail!("empty voice name in {expr:?}");
        }
        terms.push(VoiceTerm { sign, name, weight });
        cur.clear();
        Ok(())
    };

    let mut in_paren = false;
    for ch in expr.chars() {
        match ch {
            '(' => {
                in_paren = true;
                cur.push(ch);
            }
            ')' => {
                in_paren = false;
                cur.push(ch);
            }
            '+' | '-' if !in_paren => {
                flush(&mut cur, sign, &mut terms)?;
                sign = if ch == '+' { 1.0 } else { -1.0 };
            }
            _ => cur.push(ch),
        }
    }
    flush(&mut cur, sign, &mut terms)?;
    Ok(terms)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_voice_blends_and_dialects() {
        let t = parse_voice_expr("af_bella(2)+af_sky(1)-am_adam(0.5)").unwrap();
        assert_eq!(t.len(), 3);
        assert_eq!(t[0].name, "af_bella");
        assert_eq!(t[0].weight, 2.0);
        assert_eq!(t[1].sign, 1.0);
        assert_eq!(t[2].sign, -1.0);
        assert_eq!(t[2].weight, 0.5);

        assert!(is_british(Some("en-gb"), "af_heart"));
        assert!(is_british(Some("b"), "af_heart"));
        assert!(is_british(None, "coral")); // coral -> bf_emma
        assert!(!is_british(None, "af_heart"));
        assert!(!is_valid_voice_name("af_heart?foo=1"));
        assert!(is_valid_voice_name("af_heart"));
    }
}
