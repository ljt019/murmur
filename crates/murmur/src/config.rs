//! Kokoro-82M configuration (`config.json`) and HuggingFace snapshot resolution/download.

use anyhow::{Context, Result, anyhow, bail};
use serde::Deserialize;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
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

pub fn download_hf_file(repo_id: &str, filename: &str, dest: &Path) -> Result<()> {
    if dest.exists() {
        return Ok(());
    }
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    let url = format!("https://huggingface.co/{repo_id}/resolve/main/{filename}");
    info!("Downloading {url} -> {}", dest.display());
    let client = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(600))
        .build()?;
    let mut req = client.get(&url);
    if let Ok(tok) = std::env::var("HF_TOKEN")
        && !tok.is_empty()
    {
        req = req.bearer_auth(tok);
    }
    let resp = req
        .send()
        .with_context(|| format!("GET {url}"))?
        .error_for_status()
        .map_err(|e| anyhow!("HF download failed for {url}: {e}"))?;
    let bytes = resp.bytes()?;
    let tmp = dest.with_extension("tmp");
    fs::write(&tmp, &bytes)?;
    fs::rename(&tmp, dest)?;
    Ok(())
}
