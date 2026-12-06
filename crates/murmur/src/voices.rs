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
        return matches!(lower.as_str(), "b" | "en-gb" | "en_gb" | "gb")
            || lower.starts_with("british");
    }
    let first = voice_expr.trim().split(['+', '-', ',', '(']).next();
    map_openai_voice(first.unwrap_or_default()).starts_with(['b', 'B'])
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
    pub fn with_optional_model_dir(model_dir: Option<PathBuf>) -> Self {
        Self {
            model_dir,
            cache_dir: murmur_cache_dir().join("voices"),
            cache: RwLock::new(HashMap::new()),
            missing: RwLock::new(HashSet::new()),
        }
    }

    pub fn list_voices(&self) -> Vec<String> {
        let dirs = std::iter::once(self.cache_dir.clone())
            .chain(self.model_dir.as_ref().map(|md| md.join("voices")));
        let mut names: Vec<String> = dirs
            .filter_map(|d| fs::read_dir(d).ok())
            .flatten()
            .flatten()
            .filter_map(|e| {
                let p = e.path();
                (p.extension()? == "pt").then(|| p.file_stem()?.to_str().map(str::to_string))?
            })
            .collect();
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
            if e.to_string().contains("HTTP 404") {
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

        let total_w: f64 = terms.iter().map(|t| t.weight as f64).sum();
        let mut combined = vec![0.0f32; VOICE_PACK_ELEMS];
        let mut canonical_parts = Vec::with_capacity(terms.len());
        for (i, term) in terms.iter().enumerate() {
            let resolved_name = map_openai_voice(&term.name);
            let pack = self.load_single(resolved_name)?;
            let scale = (term.sign as f64 * (term.weight as f64 / total_w)) as f32;
            for (dst, &src) in combined.iter_mut().zip(pack.data.iter()) {
                *dst += src * scale;
            }
            let op = match (i, term.sign >= 0.0) {
                (0, _) => "",
                (_, true) => "+",
                (_, false) => "-",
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
        terms.push(VoiceTerm { sign, name, weight });
        cur.clear();
        Ok(())
    };

    let mut in_paren = false;
    for ch in expr.chars() {
        match ch {
            '(' | ')' => {
                in_paren = ch == '(';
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
    if terms.len() > 16 {
        bail!("voice expression has too many terms (max 16)");
    }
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
        assert!(!is_valid_voice_name("../etc/passwd"));
        assert!(!is_valid_voice_name(""));
        assert!(is_valid_voice_name("af_heart"));
    }

    #[test]
    fn rejects_malformed_and_abusive_voice_expressions() {
        for bad in [
            "",
            "+af_heart",
            "af_heart+",
            "af_heart+-af_sky",
            "af_heart(1",
            "af_heart()",
            "af_heart(1)extra",
            "af_heart(0)",
            "af_heart(-1)",
            "af_heart(NaN)",
            "af_heart(inf)",
            "af_heart(1+2)",
            &vec!["af_heart"; 17].join("+"),
        ] {
            assert!(parse_voice_expr(bad).is_err(), "expected err for {bad:?}");
        }
        // Leading/missing name before parens parses as empty name and fails validation.
        let empty = parse_voice_expr("(1)").unwrap();
        assert!(!is_valid_voice_name(&empty[0].name));
        // Large finite weights sum cleanly in f64 without overflowing to inf.
        let big = parse_voice_expr("af_heart(1e38)+af_bella(1e38)").unwrap();
        let total: f64 = big.iter().map(|t| t.weight as f64).sum();
        assert!(total.is_finite() && (big[0].weight as f64 / total - 0.5).abs() < 1e-6);
    }
}
