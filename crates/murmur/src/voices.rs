//! Voice pack manager: lazy `.pt` loading, OpenAI voice aliases, and weighted voice blending
//! (`af_heart+af_bella`, `af_bella(2)+af_sky(1)`, `af_heart-am_adam`).

use crate::config::{DEFAULT_REPO_ID, download_hf_file};
use crate::pt::load_single_tensor;
use anyhow::{Result, bail};
use parking_lot::RwLock;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// `[510, 256]` voice style embedding pack.
#[derive(Clone)]
pub struct VoicePack {
    pub data: Arc<[f32]>, // length 510 * 256
}

impl VoicePack {
    /// Returns the 256-d style vector for a phoneme string of length `phoneme_len` (`1..=510`),
    /// matching `KPipeline.infer`: `pack[len(ps) - 1]`.
    pub fn style_for_len(&self, phoneme_len: usize) -> &[f32] {
        let idx = phoneme_len.saturating_sub(1).min(509);
        &self.data[idx * 256..(idx + 1) * 256]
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

pub struct VoiceManager {
    model_dir: PathBuf,
    cache_dir: PathBuf,
    cache: RwLock<HashMap<String, VoicePack>>,
}

impl VoiceManager {
    pub fn new(model_dir: PathBuf) -> Self {
        let home = std::env::var("HOME").unwrap_or_else(|_| "/root".to_string());
        let cache_dir = PathBuf::from(home).join(".cache/murmur/voices");
        Self {
            model_dir,
            cache_dir,
            cache: RwLock::new(HashMap::new()),
        }
    }

    pub fn list_voices(&self) -> Vec<String> {
        let mut names = Vec::new();
        for dir in [self.model_dir.join("voices"), self.cache_dir.clone()] {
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
        if voice.contains("..") || voice.contains('/') || voice.contains('\\') {
            bail!("invalid voice name: {voice:?}");
        }
        let in_model = self.model_dir.join("voices").join(format!("{voice}.pt"));
        if in_model.exists() {
            return Ok(in_model);
        }
        let in_cache = self.cache_dir.join(format!("{voice}.pt"));
        if in_cache.exists() {
            return Ok(in_cache);
        }
        download_hf_file(DEFAULT_REPO_ID, &format!("voices/{voice}.pt"), &in_cache)?;
        Ok(in_cache)
    }

    fn load_single(&self, raw_name: &str) -> Result<VoicePack> {
        let name = map_openai_voice(raw_name.trim());
        if let Some(pack) = self.cache.read().get(name) {
            return Ok(pack.clone());
        }
        let path = self.resolve_single_path(name)?;
        let t = load_single_tensor(&path)?;
        if t.data.len() != 510 * 256 {
            bail!(
                "voice {} has unexpected shape {:?} (expected [510, 1, 256])",
                path.display(),
                t.shape
            );
        }
        let pack = VoicePack {
            data: Arc::from(t.data),
        };
        self.cache.write().insert(name.to_string(), pack.clone());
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
        // Normalize comma delimiter to '+'
        let normalized = cleaned.replace(',', "+");
        if let Some(pack) = self.cache.read().get(&normalized) {
            return Ok((normalized, pack.clone()));
        }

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
        let mut combined = vec![0.0f32; 510 * 256];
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

        let pack = VoicePack {
            data: Arc::from(combined),
        };
        let canonical = canonical_parts.concat();
        self.cache.write().insert(normalized, pack.clone());
        Ok((canonical, pack))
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

    #[allow(dead_code)]
    pub fn model_dir(&self) -> &Path {
        &self.model_dir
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
    fn parses_voice_blends() {
        let t = parse_voice_expr("af_bella(2)+af_sky(1)-am_adam(0.5)").unwrap();
        assert_eq!(t.len(), 3);
        assert_eq!(t[0].name, "af_bella");
        assert_eq!(t[0].weight, 2.0);
        assert_eq!(t[1].sign, 1.0);
        assert_eq!(t[2].sign, -1.0);
        assert_eq!(t[2].weight, 0.5);
    }
}
