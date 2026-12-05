//! Pure-Rust PyTorch `.pth` / `.pt` loader backed by `pytorch-reader`.
//!
//! Zero Python, zero libtorch, zero FFI: `kokoro-v1_0.pth` is loaded via `pytorch_reader`
//! (Burn's standalone checkpoint reader), and bare root-tensor voice packs (`voices/*.pt`,
//! saved via `torch.save(tensor)` rather than a dict) are read directly from their ZIP storage
//! (with automatic fallback to a single-tensor dict if wrapped).

use anyhow::{Context, Result, bail};
use half::{bf16, f16};
use pytorch_reader::{DType, PytorchReader, Tensor};
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use zip::ZipArchive;

#[derive(Debug, Clone)]
pub struct PtTensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

fn tensor_to_f32(t: &Tensor) -> Result<PtTensor> {
    let bytes = t
        .read()
        .with_context(|| format!("reading tensor {:?} ({:?})", t.name, t.dtype()))?;
    let data: Vec<f32> = match t.dtype() {
        DType::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect(),
        DType::F16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f16::from_le_bytes(c).to_f32())
            .collect(),
        DType::BF16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16::from_le_bytes(c).to_f32())
            .collect(),
        DType::F64 => bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| f64::from_le_bytes(c) as f32)
            .collect(),
        DType::I64 => bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| i64::from_le_bytes(c) as f32)
            .collect(),
        DType::I32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_le_bytes(c) as f32)
            .collect(),
        other => bail!("unsupported dtype {other:?} for tensor {:?}", t.name),
    };
    Ok(PtTensor {
        shape: t.shape().to_vec(),
        data,
    })
}

/// Loads a single-tensor `.pt` file (used for Kokoro voice packs `[510, 1, 256]`).
///
/// Accepts both dict-wrapped single tensors (via `pytorch_reader`) and bare `torch.save(tensor)`
/// ZIP archives (where `pytorch_reader` expects a root dict).
pub fn load_single_tensor(path: &Path) -> Result<PtTensor> {
    if let Ok(reader) = PytorchReader::new(path)
        && reader.len() == 1
        && let Some(t) = reader.tensors().values().next()
    {
        return tensor_to_f32(t);
    }

    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut archive = ZipArchive::new(file).with_context(|| format!("zip {}", path.display()))?;

    let mut storage_name = None;
    let mut byteorder_name = None;
    for i in 0..archive.len() {
        let name = archive.by_index(i)?.name()?.into_owned();
        if name.ends_with("/byteorder") || name == "byteorder" {
            byteorder_name = Some(name);
        } else if !name.contains("/.data/") && (name.ends_with("/data/0") || name == "data/0") {
            storage_name = Some(name);
        }
    }

    if let Some(bo_name) = byteorder_name {
        let mut bo = String::new();
        archive.by_name(&bo_name)?.read_to_string(&mut bo)?;
        if bo.trim() != "little" {
            bail!(
                "unsupported byteorder {:?} in {}",
                bo.trim(),
                path.display()
            );
        }
    }

    let storage_name =
        storage_name.with_context(|| format!("no data/0 storage entry in {}", path.display()))?;
    let mut raw = Vec::new();
    archive.by_name(&storage_name)?.read_to_end(&mut raw)?;
    if raw.len() % 4 != 0 {
        bail!(
            "storage {storage_name} byte length {} is not a multiple of 4 in {}",
            raw.len(),
            path.display()
        );
    }
    let data: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    let shape = if data.len() == 510 * 256 {
        vec![510, 1, 256]
    } else {
        vec![data.len()]
    };
    Ok(PtTensor { shape, data })
}

/// Loads `kokoro-v1_0.pth`: returns flat `HashMap<String, PtTensor>` keyed as
/// `"{section}.{key_without_module_prefix}"` (e.g. `"bert.embeddings.word_embeddings.weight"`).
pub fn load_kokoro_checkpoint(path: &Path) -> Result<HashMap<String, PtTensor>> {
    let reader = PytorchReader::new(path)
        .with_context(|| format!("opening PyTorch checkpoint {}", path.display()))?;
    let mut tensors = HashMap::with_capacity(reader.len());
    for (raw_key, tensor) in reader.tensors() {
        let full_key = match raw_key.split_once('.') {
            Some((section, rest)) => {
                let clean = rest.strip_prefix("module.").unwrap_or(rest);
                format!("{section}.{clean}")
            }
            None => raw_key.clone(),
        };
        tensors.insert(full_key, tensor_to_f32(tensor)?);
    }
    Ok(tensors)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::resolve_model_dir;

    #[test]
    fn loads_cached_kokoro_checkpoint_and_voice() {
        let dir = if let Ok(d) = std::env::var("MURMUR_MODEL_DIR") {
            std::path::PathBuf::from(d)
        } else {
            let Ok(d) = resolve_model_dir(None) else {
                return;
            };
            d
        };
        let voice_path = dir.join("voices/af_heart.pt");
        let ckpt_path = dir.join("kokoro-v1_0.pth");
        if !voice_path.is_file() || !ckpt_path.is_file() {
            return;
        }
        let voice = load_single_tensor(&voice_path).unwrap();
        assert_eq!(voice.shape, vec![510, 1, 256]);
        assert_eq!(voice.data.len(), 510 * 256);

        let ckpt = load_kokoro_checkpoint(&ckpt_path).unwrap();
        assert!(ckpt.len() >= 500, "got {} tensors", ckpt.len());
        assert_eq!(
            ckpt["bert.embeddings.word_embeddings.weight"].shape,
            vec![178, 128]
        );
        assert_eq!(
            ckpt["decoder.generator.ups.0.weight_v"].shape,
            vec![512, 256, 20]
        );
        assert_eq!(
            ckpt["text_encoder.lstm.weight_ih_l0"].shape,
            vec![1024, 512]
        );
    }
}
