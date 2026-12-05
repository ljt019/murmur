//! Pure-Rust PyTorch `.pth` / `.pt` archive loader (ZIP + Pickle protocol 2-5).
//!
//! Zero Python, zero libtorch, zero FFI: parses `data.pkl` to resolve tensor shapes, offsets,
//! strides, and storage keys, then reads raw little-endian `f32` bytes directly from `data/<key>`.

use anyhow::{Context, Result, anyhow, bail};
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

#[allow(dead_code)]
#[derive(Debug, Clone)]
enum PyVal {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Bytes(Vec<u8>),
    Tuple(Vec<PyVal>),
    List(Vec<PyVal>),
    Dict(Vec<(PyVal, PyVal)>),
    Global(String, String),
    Storage {
        dtype: String,
        key: String,
        size: usize,
    },
    TensorMeta {
        storage_key: String,
        dtype: String,
        offset: usize,
        shape: Vec<usize>,
        stride: Vec<usize>,
    },
    Mark,
}

impl PyVal {
    fn as_str(&self) -> Option<&str> {
        match self {
            PyVal::Str(s) => Some(s),
            _ => None,
        }
    }
    fn as_usize(&self) -> Option<usize> {
        match self {
            PyVal::Int(i) if *i >= 0 => Some(*i as usize),
            _ => None,
        }
    }
    fn as_tuple_slice(&self) -> Option<&[PyVal]> {
        match self {
            PyVal::Tuple(v) | PyVal::List(v) => Some(v),
            _ => None,
        }
    }
}

struct PickleVm<'a> {
    buf: &'a [u8],
    pos: usize,
    stack: Vec<PyVal>,
    memo: HashMap<u32, PyVal>,
    next_memo: u32,
}

impl<'a> PickleVm<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self {
            buf,
            pos: 0,
            stack: Vec::with_capacity(256),
            memo: HashMap::new(),
            next_memo: 0,
        }
    }

    fn read_u8(&mut self) -> Result<u8> {
        if self.pos >= self.buf.len() {
            bail!("unexpected EOF in pickle at {}", self.pos);
        }
        let b = self.buf[self.pos];
        self.pos += 1;
        Ok(b)
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos + n > self.buf.len() {
            bail!("unexpected EOF reading {n} bytes at {}", self.pos);
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn read_line(&mut self) -> Result<String> {
        let start = self.pos;
        while self.pos < self.buf.len() && self.buf[self.pos] != b'\n' {
            self.pos += 1;
        }
        if self.pos >= self.buf.len() {
            bail!("unterminated pickle line at {start}");
        }
        let s = std::str::from_utf8(&self.buf[start..self.pos])?.to_string();
        self.pos += 1;
        Ok(s)
    }

    fn pop(&mut self) -> Result<PyVal> {
        self.stack
            .pop()
            .ok_or_else(|| anyhow!("pickle stack underflow at {}", self.pos))
    }

    fn pop_mark(&mut self) -> Result<Vec<PyVal>> {
        let idx = self
            .stack
            .iter()
            .rposition(|v| matches!(v, PyVal::Mark))
            .ok_or_else(|| anyhow!("missing MARK on pickle stack at {}", self.pos))?;
        let items = self.stack.drain(idx + 1..).collect();
        self.stack.pop(); // pop Mark
        Ok(items)
    }

    fn run(&mut self) -> Result<PyVal> {
        loop {
            let op = self.read_u8()?;
            match op {
                // PROTO
                0x80 => {
                    let _ver = self.read_u8()?;
                }
                // FRAME
                0x95 => {
                    let _len = self.read_bytes(8)?;
                }
                // STOP
                b'.' => return self.pop(),
                // MARK
                b'(' => self.stack.push(PyVal::Mark),
                // EMPTY_TUPLE
                b')' => self.stack.push(PyVal::Tuple(Vec::new())),
                // EMPTY_LIST
                b']' => self.stack.push(PyVal::List(Vec::new())),
                // EMPTY_DICT
                b'}' => self.stack.push(PyVal::Dict(Vec::new())),
                // NONE
                b'N' => self.stack.push(PyVal::None),
                // NEWTRUE / NEWFALSE
                0x88 => self.stack.push(PyVal::Bool(true)),
                0x89 => self.stack.push(PyVal::Bool(false)),
                // BININT (4-byte LE signed)
                b'J' => {
                    let b = self.read_bytes(4)?;
                    let v = i32::from_le_bytes(b.try_into().unwrap()) as i64;
                    self.stack.push(PyVal::Int(v));
                }
                // BININT1 (1-byte unsigned)
                b'K' => {
                    let v = self.read_u8()? as i64;
                    self.stack.push(PyVal::Int(v));
                }
                // BININT2 (2-byte LE unsigned)
                b'M' => {
                    let b = self.read_bytes(2)?;
                    let v = u16::from_le_bytes(b.try_into().unwrap()) as i64;
                    self.stack.push(PyVal::Int(v));
                }
                // LONG1
                0x8a => {
                    let n = self.read_u8()? as usize;
                    let b = self.read_bytes(n)?;
                    let mut v = 0i64;
                    if n > 0 {
                        let neg = (b[n - 1] & 0x80) != 0;
                        let mut acc = if neg { -1i64 } else { 0i64 };
                        for i in (0..n.min(8)).rev() {
                            acc = (acc << 8) | (b[i] as i64);
                        }
                        v = acc;
                    }
                    self.stack.push(PyVal::Int(v));
                }
                // BINFLOAT (8-byte BE f64)
                b'G' => {
                    let b = self.read_bytes(8)?;
                    let v = f64::from_be_bytes(b.try_into().unwrap());
                    self.stack.push(PyVal::Float(v));
                }
                // SHORT_BINUNICODE
                0x8c => {
                    let n = self.read_u8()? as usize;
                    let s = std::str::from_utf8(self.read_bytes(n)?)?.to_string();
                    self.stack.push(PyVal::Str(s));
                }
                // BINUNICODE
                b'X' => {
                    let n = u32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()) as usize;
                    let s = std::str::from_utf8(self.read_bytes(n)?)?.to_string();
                    self.stack.push(PyVal::Str(s));
                }
                // SHORT_BINBYTES
                b'C' => {
                    let n = self.read_u8()? as usize;
                    let b = self.read_bytes(n)?.to_vec();
                    self.stack.push(PyVal::Bytes(b));
                }
                // BINBYTES
                b'B' => {
                    let n = u32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()) as usize;
                    let b = self.read_bytes(n)?.to_vec();
                    self.stack.push(PyVal::Bytes(b));
                }
                // TUPLE
                b't' => {
                    let items = self.pop_mark()?;
                    self.stack.push(PyVal::Tuple(items));
                }
                // TUPLE1 / TUPLE2 / TUPLE3
                0x85 => {
                    let a = self.pop()?;
                    self.stack.push(PyVal::Tuple(vec![a]));
                }
                0x86 => {
                    let b = self.pop()?;
                    let a = self.pop()?;
                    self.stack.push(PyVal::Tuple(vec![a, b]));
                }
                0x87 => {
                    let c = self.pop()?;
                    let b = self.pop()?;
                    let a = self.pop()?;
                    self.stack.push(PyVal::Tuple(vec![a, b, c]));
                }
                // LIST
                b'l' => {
                    let items = self.pop_mark()?;
                    self.stack.push(PyVal::List(items));
                }
                // APPEND
                b'a' => {
                    let val = self.pop()?;
                    match self.stack.last_mut() {
                        Some(PyVal::List(v)) => v.push(val),
                        _ => bail!("APPEND target is not a list"),
                    }
                }
                // APPENDS
                b'e' => {
                    let items = self.pop_mark()?;
                    match self.stack.last_mut() {
                        Some(PyVal::List(v)) => v.extend(items),
                        _ => bail!("APPENDS target is not a list"),
                    }
                }
                // SETITEM
                b's' => {
                    let val = self.pop()?;
                    let key = self.pop()?;
                    match self.stack.last_mut() {
                        Some(PyVal::Dict(d)) => d.push((key, val)),
                        _ => bail!("SETITEM target is not a dict"),
                    }
                }
                // SETITEMS
                b'u' => {
                    let items = self.pop_mark()?;
                    if !items.len().is_multiple_of(2) {
                        bail!("SETITEMS odd item count");
                    }
                    match self.stack.last_mut() {
                        Some(PyVal::Dict(d)) => {
                            let mut it = items.into_iter();
                            while let (Some(k), Some(v)) = (it.next(), it.next()) {
                                d.push((k, v));
                            }
                        }
                        _ => bail!("SETITEMS target is not a dict"),
                    }
                }
                // BINPUT / LONG_BINPUT / MEMOIZE
                b'q' => {
                    let idx = self.read_u8()? as u32;
                    let top = self
                        .stack
                        .last()
                        .ok_or_else(|| anyhow!("empty stack on BINPUT"))?
                        .clone();
                    self.memo.insert(idx, top);
                }
                b'r' => {
                    let idx = u32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap());
                    let top = self
                        .stack
                        .last()
                        .ok_or_else(|| anyhow!("empty stack on LONG_BINPUT"))?
                        .clone();
                    self.memo.insert(idx, top);
                }
                0x94 => {
                    let top = self
                        .stack
                        .last()
                        .ok_or_else(|| anyhow!("empty stack on MEMOIZE"))?
                        .clone();
                    let idx = self.next_memo;
                    self.next_memo += 1;
                    self.memo.insert(idx, top);
                }
                // BINGET / LONG_BINGET
                b'h' => {
                    let idx = self.read_u8()? as u32;
                    let v = self
                        .memo
                        .get(&idx)
                        .ok_or_else(|| anyhow!("BINGET missing memo {idx}"))?
                        .clone();
                    self.stack.push(v);
                }
                b'j' => {
                    let idx = u32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap());
                    let v = self
                        .memo
                        .get(&idx)
                        .ok_or_else(|| anyhow!("LONG_BINGET missing memo {idx}"))?
                        .clone();
                    self.stack.push(v);
                }
                // GLOBAL (two newline-terminated strings)
                b'c' => {
                    let module = self.read_line()?;
                    let name = self.read_line()?;
                    self.stack.push(PyVal::Global(module, name));
                }
                // STACK_GLOBAL
                0x93 => {
                    let name = self
                        .pop()?
                        .as_str()
                        .ok_or_else(|| anyhow!("STACK_GLOBAL name not str"))?
                        .to_string();
                    let module = self
                        .pop()?
                        .as_str()
                        .ok_or_else(|| anyhow!("STACK_GLOBAL module not str"))?
                        .to_string();
                    self.stack.push(PyVal::Global(module, name));
                }
                // BINPERSID (persistent storage reference)
                b'Q' => {
                    let pid = self.pop()?;
                    let items = pid
                        .as_tuple_slice()
                        .ok_or_else(|| anyhow!("BINPERSID expected tuple"))?;
                    if items.len() >= 5 && items[0].as_str() == Some("storage") {
                        let dtype = match &items[1] {
                            PyVal::Global(_, name) => name.clone(),
                            PyVal::Str(s) => s.clone(),
                            other => format!("{other:?}"),
                        };
                        let key = items[2]
                            .as_str()
                            .ok_or_else(|| anyhow!("storage key not str"))?
                            .to_string();
                        let size = items[4]
                            .as_usize()
                            .ok_or_else(|| anyhow!("storage size not usize"))?;
                        self.stack.push(PyVal::Storage { dtype, key, size });
                    } else {
                        self.stack.push(pid);
                    }
                }
                // REDUCE
                b'R' => {
                    let args = self.pop()?;
                    let func = self.pop()?;
                    let res = self.eval_reduce(func, args)?;
                    self.stack.push(res);
                }
                // BUILD (ignore metadata/state dicts attached to OrderedDict or tensors)
                b'b' => {
                    let _state = self.pop()?;
                    // Leave target object on stack unchanged.
                }
                // NEWOBJ
                0x81 => {
                    let args = self.pop()?;
                    let cls = self.pop()?;
                    let res = self.eval_reduce(cls, args)?;
                    self.stack.push(res);
                }
                // POP
                b'0' => {
                    let _ = self.pop()?;
                }
                other => {
                    bail!(
                        "unsupported pickle opcode 0x{other:02x} ({:?}) at byte {}",
                        other as char,
                        self.pos - 1
                    );
                }
            }
        }
    }

    fn eval_reduce(&self, func: PyVal, args: PyVal) -> Result<PyVal> {
        let PyVal::Global(module, name) = func else {
            return Ok(PyVal::None);
        };
        if module == "collections" && name == "OrderedDict" {
            let mut entries = Vec::new();
            if let Some(items) = args.as_tuple_slice()
                && let Some(PyVal::List(pairs)) = items.first()
            {
                for pair in pairs {
                    if let Some(kv) = pair.as_tuple_slice()
                        && kv.len() == 2
                    {
                        entries.push((kv[0].clone(), kv[1].clone()));
                    }
                }
            }
            return Ok(PyVal::Dict(entries));
        }
        if module == "torch._utils" && name == "_rebuild_tensor_v2" {
            let items = args
                .as_tuple_slice()
                .ok_or_else(|| anyhow!("_rebuild_tensor_v2 args not tuple"))?;
            if items.len() < 4 {
                bail!("_rebuild_tensor_v2 expected >= 4 args, got {}", items.len());
            }
            let PyVal::Storage { dtype, key, .. } = &items[0] else {
                bail!("_rebuild_tensor_v2 arg 0 is not Storage");
            };
            let offset = items[1]
                .as_usize()
                .ok_or_else(|| anyhow!("_rebuild_tensor_v2 offset invalid"))?;
            let shape: Vec<usize> = items[2]
                .as_tuple_slice()
                .ok_or_else(|| anyhow!("_rebuild_tensor_v2 shape not tuple"))?
                .iter()
                .map(|v| v.as_usize().ok_or_else(|| anyhow!("bad shape dim")))
                .collect::<Result<_>>()?;
            let stride: Vec<usize> = items[3]
                .as_tuple_slice()
                .ok_or_else(|| anyhow!("_rebuild_tensor_v2 stride not tuple"))?
                .iter()
                .map(|v| v.as_usize().ok_or_else(|| anyhow!("bad stride dim")))
                .collect::<Result<_>>()?;
            return Ok(PyVal::TensorMeta {
                storage_key: key.clone(),
                dtype: dtype.clone(),
                offset,
                shape,
                stride,
            });
        }
        // Any other constructor (e.g. OrderedDict hooks) -> None
        Ok(PyVal::None)
    }
}

#[allow(clippy::too_many_arguments)]
fn read_tensor_from_zip(
    archive: &mut ZipArchive<File>,
    prefix: &str,
    storage_cache: &mut HashMap<String, Vec<f32>>,
    storage_key: &str,
    dtype: &str,
    offset: usize,
    shape: &[usize],
    stride: &[usize],
) -> Result<PtTensor> {
    if dtype != "FloatStorage" {
        bail!("unsupported PyTorch storage dtype {dtype} (expected FloatStorage)");
    }
    if !storage_cache.contains_key(storage_key) {
        let entry_name = format!("{prefix}data/{storage_key}");
        let mut entry = archive
            .by_name(&entry_name)
            .with_context(|| format!("missing zip entry {entry_name}"))?;
        let mut raw = Vec::with_capacity(entry.size() as usize);
        entry.read_to_end(&mut raw)?;
        if !raw.len().is_multiple_of(4) {
            bail!(
                "storage {entry_name} byte len {} not divisible by 4",
                raw.len()
            );
        }
        let mut floats = vec![0.0f32; raw.len() / 4];
        let (chunks, _) = raw.as_chunks::<4>();
        for (dst, &chunk) in floats.iter_mut().zip(chunks) {
            *dst = f32::from_le_bytes(chunk);
        }
        storage_cache.insert(storage_key.to_string(), floats);
    }
    let storage = &storage_cache[storage_key];
    let numel: usize = shape.iter().product();

    // Verify contiguous row-major stride (all tensors in Kokoro-82M are contiguous).
    let mut expected_stride = 1usize;
    let mut contiguous = true;
    for (&dim, &st) in shape.iter().rev().zip(stride.iter().rev()) {
        if dim > 1 && st != expected_stride {
            contiguous = false;
            break;
        }
        expected_stride *= dim;
    }

    let data = if contiguous {
        if offset + numel > storage.len() {
            bail!(
                "tensor slice {offset}..{} exceeds storage {storage_key} len {}",
                offset + numel,
                storage.len()
            );
        }
        storage[offset..offset + numel].to_vec()
    } else {
        // General strided fallback
        let mut out = Vec::with_capacity(numel);
        let ndim = shape.len();
        let mut idx = vec![0usize; ndim];
        for _ in 0..numel {
            let mut pos = offset;
            for d in 0..ndim {
                pos += idx[d] * stride[d];
            }
            out.push(storage[pos]);
            for d in (0..ndim).rev() {
                idx[d] += 1;
                if idx[d] < shape[d] {
                    break;
                }
                idx[d] = 0;
            }
        }
        out
    };

    Ok(PtTensor {
        shape: shape.to_vec(),
        data,
    })
}

fn find_pkl_entry(archive: &ZipArchive<File>) -> Result<(String, String)> {
    for i in 0..archive.len() {
        let name = archive.name_for_index(i).unwrap_or("");
        if let Some(prefix) = name.strip_suffix("data.pkl") {
            return Ok((name.to_string(), prefix.to_string()));
        }
    }
    bail!("PyTorch archive missing data.pkl")
}

/// Loads a single-tensor `.pt` file (e.g. a Kokoro voice pack `[510, 1, 256]`).
pub fn load_single_tensor(path: &Path) -> Result<PtTensor> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut archive = ZipArchive::new(file).with_context(|| format!("zip {}", path.display()))?;
    let (pkl_name, prefix) = find_pkl_entry(&archive)?;
    let mut pkl_bytes = Vec::new();
    archive.by_name(&pkl_name)?.read_to_end(&mut pkl_bytes)?;
    let root = PickleVm::new(&pkl_bytes).run()?;
    let mut cache = HashMap::new();
    match root {
        PyVal::TensorMeta {
            storage_key,
            dtype,
            offset,
            shape,
            stride,
        } => read_tensor_from_zip(
            &mut archive,
            &prefix,
            &mut cache,
            &storage_key,
            &dtype,
            offset,
            &shape,
            &stride,
        ),
        other => bail!(
            "expected single tensor in {}, got {other:?}",
            path.display()
        ),
    }
}

/// Loads `kokoro-v1_0.pth`: returns flat `HashMap<String, PtTensor>` keyed as
/// `"{section}.{key_without_module_prefix}"` (e.g. `"bert.embeddings.word_embeddings.weight"`).
pub fn load_kokoro_checkpoint(path: &Path) -> Result<HashMap<String, PtTensor>> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut archive = ZipArchive::new(file).with_context(|| format!("zip {}", path.display()))?;
    let (pkl_name, prefix) = find_pkl_entry(&archive)?;
    let mut pkl_bytes = Vec::new();
    archive.by_name(&pkl_name)?.read_to_end(&mut pkl_bytes)?;
    let root = PickleVm::new(&pkl_bytes).run()?;

    let PyVal::Dict(top_entries) = root else {
        bail!("expected top-level dict in {}", path.display());
    };
    let mut storage_cache = HashMap::new();
    let mut tensors = HashMap::new();

    for (top_k, sub_v) in top_entries {
        let Some(section) = top_k.as_str() else {
            continue;
        };
        let PyVal::Dict(sub_entries) = sub_v else {
            continue;
        };
        for (k, v) in sub_entries {
            let Some(raw_name) = k.as_str() else {
                continue;
            };
            let clean_name = raw_name.strip_prefix("module.").unwrap_or(raw_name);
            let full_key = format!("{section}.{clean_name}");
            if let PyVal::TensorMeta {
                storage_key,
                dtype,
                offset,
                shape,
                stride,
            } = v
            {
                let t = read_tensor_from_zip(
                    &mut archive,
                    &prefix,
                    &mut storage_cache,
                    &storage_key,
                    &dtype,
                    offset,
                    &shape,
                    &stride,
                )?;
                tensors.insert(full_key, t);
            }
        }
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
