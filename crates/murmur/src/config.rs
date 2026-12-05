//! Kokoro-82M configuration (`config.json`) and HuggingFace snapshot resolution/download.

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
use tracing::info;

pub const DEFAULT_REPO_ID: &str = "hexgrad/Kokoro-82M";
pub const SAMPLE_RATE: u32 = 24_000;
pub const MAX_PHONEMES: usize = 510;

#[allow(dead_code)]
#[derive(Debug, Clone, Deserialize)]
pub struct IstftNetConfig {
    pub upsample_kernel_sizes: Vec<usize>,
    pub upsample_rates: Vec<usize>,
    pub gen_istft_hop_size: usize,
    pub gen_istft_n_fft: usize,
    pub resblock_dilation_sizes: Vec<Vec<usize>>,
    pub resblock_kernel_sizes: Vec<usize>,
    pub upsample_initial_channel: usize,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Deserialize)]
pub struct PlbertConfig {
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub num_hidden_layers: usize,
    #[serde(default)]
    pub dropout: f32,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Deserialize)]
pub struct KokoroConfig {
    pub istftnet: IstftNetConfig,
    pub dim_in: usize,
    pub hidden_dim: usize,
    pub max_conv_dim: usize,
    pub max_dur: usize,
    pub multispeaker: bool,
    pub n_layer: usize,
    pub n_mels: usize,
    pub n_token: usize,
    pub style_dim: usize,
    pub text_encoder_kernel_size: usize,
    pub plbert: PlbertConfig,
    pub vocab: HashMap<String, i32>,
}

impl KokoroConfig {
    pub fn load(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)
            .with_context(|| format!("reading config {}", path.display()))?;
        let cfg: Self = serde_json::from_str(&text)
            .with_context(|| format!("parsing config {}", path.display()))?;
        Ok(cfg)
    }

    pub fn char_vocab(&self) -> HashMap<char, i32> {
        let mut map = HashMap::with_capacity(self.vocab.len());
        for (k, &v) in &self.vocab {
            let mut chars = k.chars();
            if let (Some(c), None) = (chars.next(), chars.next()) {
                map.insert(c, v);
            }
        }
        map
    }

    /// Converts a phoneme string to `[0, id_0, ..., id_{n-1}, 0]` matching `KModel.forward`.
    pub fn encode_phonemes(&self, phonemes: &str) -> Result<Vec<i32>> {
        let char_vocab = self.char_vocab();
        let mut ids = Vec::with_capacity(phonemes.chars().count() + 2);
        ids.push(0);
        for ch in phonemes.chars() {
            if let Some(&id) = char_vocab.get(&ch) {
                ids.push(id);
            }
        }
        ids.push(0);
        if ids.len() > self.plbert.max_position_embeddings {
            bail!(
                "encoded phoneme length {} exceeds max_position_embeddings {}",
                ids.len(),
                self.plbert.max_position_embeddings
            );
        }
        Ok(ids)
    }
}

fn hf_cache_dir() -> PathBuf {
    if let Ok(p) = std::env::var("HF_HUB_CACHE") {
        return PathBuf::from(p);
    }
    if let Ok(p) = std::env::var("HF_HOME") {
        return PathBuf::from(p).join("hub");
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| "/root".to_string());
    PathBuf::from(home).join(".cache/huggingface/hub")
}

/// Resolves a local Kokoro-82M directory, checking:
/// 1. Explicit `--model-dir` path
/// 2. Existing HuggingFace hub snapshot in `$HF_HOME/hub/models--hexgrad--Kokoro-82M/snapshots/*`
/// 3. Downloading `config.json` and `kokoro-v1_0.pth` into `~/.cache/murmur/kokoro-82m/` if needed.
pub fn resolve_model_dir(explicit: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = explicit {
        if p.join("kokoro-v1_0.pth").exists() && p.join("config.json").exists() {
            return Ok(p.to_path_buf());
        }
        bail!(
            "model directory {} missing config.json or kokoro-v1_0.pth",
            p.display()
        );
    }

    let hf_snaps = hf_cache_dir().join("models--hexgrad--Kokoro-82M/snapshots");
    if let Ok(entries) = fs::read_dir(&hf_snaps) {
        let mut dirs: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.join("kokoro-v1_0.pth").exists() && p.join("config.json").exists())
            .collect();
        dirs.sort();
        if let Some(snap) = dirs.pop() {
            return Ok(snap);
        }
    }

    let home = std::env::var("HOME").unwrap_or_else(|_| "/root".to_string());
    let local_cache = PathBuf::from(home).join(".cache/murmur/kokoro-82m");
    if local_cache.join("kokoro-v1_0.pth").exists() && local_cache.join("config.json").exists() {
        return Ok(local_cache);
    }

    fs::create_dir_all(local_cache.join("voices"))?;
    download_hf_file(
        DEFAULT_REPO_ID,
        "config.json",
        &local_cache.join("config.json"),
    )?;
    download_hf_file(
        DEFAULT_REPO_ID,
        "kokoro-v1_0.pth",
        &local_cache.join("kokoro-v1_0.pth"),
    )?;
    Ok(local_cache)
}

fn extract_sha256_etag(raw: &str) -> Option<String> {
    let trimmed = raw
        .trim()
        .strip_prefix("W/")
        .unwrap_or(raw.trim())
        .trim_matches('"');
    if trimmed.len() == 64 && trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        Some(trimmed.to_ascii_lowercase())
    } else {
        None
    }
}

pub fn download_hf_file(repo_id: &str, filename: &str, dest: &Path) -> Result<()> {
    if dest.exists() {
        return Ok(());
    }
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    let _ = rustls_graviola::default_provider().install_default();
    let url = format!("https://huggingface.co/{repo_id}/resolve/main/{filename}");
    info!("Downloading {url} -> {}", dest.display());

    // Issue the initial HF request without auto-redirect so we capture `x-linked-etag` (the true
    // LFS SHA-256) from huggingface.co and never forward `HF_TOKEN` to third-party CDN hosts.
    let no_redirect_agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(600)))
        .max_redirects(0)
        .http_status_as_error(false)
        .build()
        .into();
    let mut req = no_redirect_agent.get(&url);
    if let Ok(tok) = std::env::var("HF_TOKEN")
        && !tok.is_empty()
    {
        req = req.header("Authorization", &format!("Bearer {tok}"));
    }
    let initial = req.call().with_context(|| format!("GET {url}"))?;
    let expected_sha256 = initial
        .headers()
        .get("x-linked-etag")
        .and_then(|v| v.to_str().ok())
        .and_then(extract_sha256_etag);

    let resp = if initial.status().is_redirection() {
        let loc = initial
            .headers()
            .get("location")
            .and_then(|v| v.to_str().ok())
            .with_context(|| format!("redirect without Location header for {url}"))?
            .to_string();
        let target_url = if loc.starts_with("http://") || loc.starts_with("https://") {
            loc
        } else {
            format!("https://huggingface.co{loc}")
        };
        let cdn_agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(600)))
            .build()
            .into();
        cdn_agent
            .get(&target_url)
            .call()
            .with_context(|| format!("GET {target_url}"))?
    } else if initial.status().is_success() {
        initial
    } else {
        bail!("HF download failed for {url}: HTTP {}", initial.status());
    };

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp = dest.with_file_name(format!(
        ".{}.{pid}.{seq}.tmp",
        dest.file_name().and_then(|n| n.to_str()).unwrap_or("dl")
    ));

    let write_res: Result<()> = (|| {
        let mut reader = resp.into_body().into_reader();
        let mut file =
            File::create(&tmp).with_context(|| format!("creating temp file {}", tmp.display()))?;
        let mut hasher = Sha256::new();
        let mut buf = [0u8; 64 * 1024];
        loop {
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            file.write_all(&buf[..n])?;
            hasher.update(&buf[..n]);
        }
        file.flush()?;
        if let Some(expected) = expected_sha256 {
            let actual: String = hasher
                .finalize()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            if actual != expected {
                bail!("SHA-256 mismatch for {url}: expected {expected}, got {actual}");
            }
        }
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = fs::rename(&tmp, dest) {
        let _ = fs::remove_file(&tmp);
        return Err(e).with_context(|| format!("renaming {} -> {}", tmp.display(), dest.display()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_hf_sha256_etags() {
        let h = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        assert_eq!(extract_sha256_etag(&format!("\"{h}\"")).as_deref(), Some(h));
        assert_eq!(
            extract_sha256_etag(&format!("W/\"{h}\"")).as_deref(),
            Some(h)
        );
        assert_eq!(extract_sha256_etag("\"not-a-sha256\""), None);
    }
}
