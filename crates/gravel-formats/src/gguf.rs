use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};

use gravel_core::{DType, GravelError, Result};
use serde::{Deserialize, Serialize};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_ALIGNMENT: u64 = 32;

/// Parsed GGUF metadata value.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            GgufValue::U8(v) => Some(v as u64),
            GgufValue::U16(v) => Some(v as u64),
            GgufValue::U32(v) => Some(v as u64),
            GgufValue::U64(v) => Some(v),
            GgufValue::I32(v) if v >= 0 => Some(v as u64),
            GgufValue::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            GgufValue::F32(v) => Some(v),
            GgufValue::F64(v) => Some(v as f32),
            GgufValue::U32(v) => Some(v as f32),
            GgufValue::I32(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            GgufValue::Bool(b) => Some(b),
            _ => None,
        }
    }

    pub fn as_string_array(&self) -> Option<Vec<String>> {
        match self {
            GgufValue::Array(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    out.push(item.as_str()?.to_string());
                }
                Some(out)
            }
            _ => None,
        }
    }

    pub fn as_f32_array(&self) -> Option<Vec<f32>> {
        match self {
            GgufValue::Array(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    out.push(item.as_f32()?);
                }
                Some(out)
            }
            _ => None,
        }
    }
}

/// Tensor descriptor inside a GGUF shard.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub dtype: DType,
    pub ggml_type_raw: u32,
    pub relative_offset: u64,
    pub file_offset: u64,
    pub byte_size: u64,
    pub shard_index: usize,
}

impl GgufTensorInfo {
    pub fn num_elements(&self) -> usize {
        self.dims.iter().product::<u64>() as usize
    }
}

/// Parsed GGUF v2/v3 file (or multi-part shard set including Qwen4 Engram PLE sidecars).
#[derive(Debug, Clone)]
pub struct GgufFile {
    pub version: u32,
    pub shards: Vec<PathBuf>,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, GgufTensorInfo>,
    pub tensor_order: Vec<String>,
    pub data_offset: u64,
    pub total_weight_bytes: u64,
}

impl GgufFile {
    /// Open a GGUF file and automatically discover companion shards (`-00001-of-00002.gguf`,
    /// Qwen4 Engram/PLE parts, etc.) in the same directory.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let primary = path.as_ref().to_path_buf();
        let shard_paths = discover_gguf_shards(&primary);
        let mut combined = parse_single_gguf(&shard_paths[0], 0)?;

        for (idx, shard_path) in shard_paths.iter().enumerate().skip(1) {
            let extra = parse_single_gguf(shard_path, idx)?;
            combined.shards.push(shard_path.clone());
            combined.total_weight_bytes += extra.total_weight_bytes;
            for name in extra.tensor_order {
                if let Some(info) = extra.tensors.get(&name) {
                    combined.tensor_order.push(name.clone());
                    combined.tensors.insert(name, info.clone());
                }
            }
        }
        Ok(combined)
    }

    pub fn architecture(&self) -> Option<&str> {
        self.metadata
            .get("general.architecture")
            .and_then(GgufValue::as_str)
    }

    pub fn model_name(&self) -> Option<&str> {
        self.metadata
            .get("general.name")
            .and_then(GgufValue::as_str)
    }

    pub fn meta_u64(&self, key: &str) -> Option<u64> {
        self.metadata.get(key).and_then(GgufValue::as_u64)
    }

    pub fn meta_f32(&self, key: &str) -> Option<f32> {
        self.metadata.get(key).and_then(GgufValue::as_f32)
    }

    pub fn meta_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(GgufValue::as_str)
    }

    /// Look up an architecture-prefixed metadata key (e.g. `qwen4moe.block_count`).
    pub fn arch_u64(&self, suffix: &str) -> Option<u64> {
        let arch = self.architecture()?;
        self.meta_u64(&format!("{arch}.{suffix}"))
    }

    pub fn arch_f32(&self, suffix: &str) -> Option<f32> {
        let arch = self.architecture()?;
        self.meta_f32(&format!("{arch}.{suffix}"))
    }
}

fn discover_gguf_shards(primary: &Path) -> Vec<PathBuf> {
    let mut out = vec![primary.to_path_buf()];
    let Some(name) = primary.file_name().and_then(|s| s.to_str()) else {
        return out;
    };
    let Some(parent) = primary.parent() else {
        return out;
    };
    // Detect standard `-00001-of-0000N.gguf` split naming
    if let Some(pos) = name.find("-00001-of-") {
        let prefix = &name[..pos];
        let rest = &name[pos + 10..];
        if let Some(total_str) = rest.strip_suffix(".gguf") {
            if let Ok(total) = total_str.parse::<usize>() {
                for idx in 2..=total {
                    let cand = parent.join(format!("{prefix}-{idx:05}-of-{total:05}.gguf"));
                    if cand.exists() {
                        out.push(cand);
                    }
                }
            }
        }
    }
    out
}

fn parse_single_gguf(path: &Path, shard_index: usize) -> Result<GgufFile> {
    let f = File::open(path)?;
    let mut r = CountingReader::new(BufReader::new(f));

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != GGUF_MAGIC {
        return Err(GravelError::InvalidFormat(format!(
            "{}: bad GGUF magic {:?}",
            path.display(),
            magic
        )));
    }

    let version = read_u32(&mut r)?;
    if version < 2 || version > 3 {
        return Err(GravelError::InvalidFormat(format!(
            "unsupported GGUF version {version}"
        )));
    }
    let tensor_count = read_u64(&mut r)? as usize;
    let kv_count = read_u64(&mut r)? as usize;

    let mut metadata = HashMap::with_capacity(kv_count);
    for _ in 0..kv_count {
        let key = read_gguf_string(&mut r)?;
        let val_type = read_u32(&mut r)?;
        let val = read_gguf_value(&mut r, val_type)?;
        metadata.insert(key, val);
    }

    let alignment = metadata
        .get("general.alignment")
        .and_then(GgufValue::as_u64)
        .unwrap_or(DEFAULT_ALIGNMENT)
        .max(1);

    let mut raw_tensors = Vec::with_capacity(tensor_count);
    for _ in 0..tensor_count {
        let name = read_gguf_string(&mut r)?;
        let n_dims = read_u32(&mut r)? as usize;
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            dims.push(read_u64(&mut r)?);
        }
        let ggml_type_raw = read_u32(&mut r)?;
        let dtype = DType::from_ggml_type(ggml_type_raw).unwrap_or(DType::F32);
        let relative_offset = read_u64(&mut r)?;
        let elems: usize = dims.iter().product::<u64>() as usize;
        let byte_size = dtype.bytes_for_elements(elems) as u64;
        raw_tensors.push((name, dims, dtype, ggml_type_raw, relative_offset, byte_size));
    }

    let header_end = r.bytes_read;
    let data_offset = align_up(header_end, alignment);

    let mut tensors = HashMap::with_capacity(tensor_count);
    let mut tensor_order = Vec::with_capacity(tensor_count);
    let mut total_weight_bytes = 0u64;

    for (name, dims, dtype, ggml_type_raw, relative_offset, byte_size) in raw_tensors {
        total_weight_bytes += byte_size;
        tensor_order.push(name.clone());
        tensors.insert(
            name.clone(),
            GgufTensorInfo {
                name,
                dims,
                dtype,
                ggml_type_raw,
                relative_offset,
                file_offset: data_offset + relative_offset,
                byte_size,
                shard_index,
            },
        );
    }

    Ok(GgufFile {
        version,
        shards: vec![path.to_path_buf()],
        metadata,
        tensors,
        tensor_order,
        data_offset,
        total_weight_bytes,
    })
}

fn align_up(v: u64, align: u64) -> u64 {
    let rem = v % align;
    if rem == 0 { v } else { v + (align - rem) }
}

struct CountingReader<R> {
    inner: R,
    bytes_read: u64,
}

impl<R: Read> CountingReader<R> {
    fn new(inner: R) -> Self {
        Self {
            inner,
            bytes_read: 0,
        }
    }
}

impl<R: Read> Read for CountingReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.bytes_read += n as u64;
        Ok(n)
    }
}

fn read_u8<R: Read>(r: &mut R) -> Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_u16<R: Read>(r: &mut R) -> Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_gguf_string<R: Read>(r: &mut R) -> Result<String> {
    let len = read_u64(r)? as usize;
    if len > 64 * 1024 * 1024 {
        return Err(GravelError::InvalidFormat(format!(
            "unreasonable GGUF string length {len}"
        )));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn read_gguf_value<R: Read>(r: &mut R, val_type: u32) -> Result<GgufValue> {
    match val_type {
        0 => Ok(GgufValue::U8(read_u8(r)?)),
        1 => Ok(GgufValue::I8(read_u8(r)? as i8)),
        2 => Ok(GgufValue::U16(read_u16(r)?)),
        3 => Ok(GgufValue::I16(read_u16(r)? as i16)),
        4 => Ok(GgufValue::U32(read_u32(r)?)),
        5 => Ok(GgufValue::I32(read_u32(r)? as i32)),
        6 => Ok(GgufValue::F32(f32::from_bits(read_u32(r)?))),
        7 => Ok(GgufValue::Bool(read_u8(r)? != 0)),
        8 => Ok(GgufValue::String(read_gguf_string(r)?)),
        9 => {
            let elem_type = read_u32(r)?;
            let count = read_u64(r)? as usize;
            let mut items = Vec::with_capacity(count.min(4096));
            for _ in 0..count {
                items.push(read_gguf_value(r, elem_type)?);
            }
            Ok(GgufValue::Array(items))
        }
        10 => Ok(GgufValue::U64(read_u64(r)?)),
        11 => Ok(GgufValue::I64(read_u64(r)? as i64)),
        12 => Ok(GgufValue::F64(f64::from_bits(read_u64(r)?))),
        other => Err(GravelError::InvalidFormat(format!(
            "unknown GGUF value type {other}"
        ))),
    }
}

/// Minimal GGUF v3 writer for model packing, NVFP4 repacking, and end-to-end tests.
pub struct GgufWriter {
    kv: Vec<(String, GgufValue)>,
    tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
}

impl Default for GgufWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl GgufWriter {
    pub fn new() -> Self {
        Self {
            kv: Vec::new(),
            tensors: Vec::new(),
        }
    }

    pub fn add_kv(&mut self, key: impl Into<String>, value: GgufValue) {
        self.kv.push((key.into(), value));
    }

    pub fn add_tensor(
        &mut self,
        name: impl Into<String>,
        dims: Vec<u64>,
        ggml_type: u32,
        data: Vec<u8>,
    ) {
        self.tensors.push((name.into(), dims, ggml_type, data));
    }

    pub fn write_to_file(&self, path: impl AsRef<Path>) -> Result<()> {
        let mut f = File::create(path)?;
        let mut header = Vec::new();
        header.extend_from_slice(GGUF_MAGIC);
        header.extend_from_slice(&3u32.to_le_bytes());
        header.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        header.extend_from_slice(&(self.kv.len() as u64).to_le_bytes());

        for (k, v) in &self.kv {
            write_gguf_str(&mut header, k);
            write_gguf_val(&mut header, v);
        }

        let mut rel_offset = 0u64;
        let mut padded_blobs: Vec<Vec<u8>> = Vec::with_capacity(self.tensors.len());
        for (name, dims, ggml_type, data) in &self.tensors {
            write_gguf_str(&mut header, name);
            header.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                header.extend_from_slice(&d.to_le_bytes());
            }
            header.extend_from_slice(&ggml_type.to_le_bytes());
            header.extend_from_slice(&rel_offset.to_le_bytes());

            let aligned = align_up(data.len() as u64, DEFAULT_ALIGNMENT) as usize;
            let mut blob = data.clone();
            blob.resize(aligned, 0);
            rel_offset += aligned as u64;
            padded_blobs.push(blob);
        }

        let aligned_header = align_up(header.len() as u64, DEFAULT_ALIGNMENT) as usize;
        header.resize(aligned_header, 0);
        f.write_all(&header)?;
        for blob in padded_blobs {
            f.write_all(&blob)?;
        }
        f.flush()?;
        Ok(())
    }
}

fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn write_gguf_val(buf: &mut Vec<u8>, v: &GgufValue) {
    match v {
        GgufValue::U8(x) => {
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.push(*x);
        }
        GgufValue::I8(x) => {
            buf.extend_from_slice(&1u32.to_le_bytes());
            buf.push(*x as u8);
        }
        GgufValue::U16(x) => {
            buf.extend_from_slice(&2u32.to_le_bytes());
            buf.extend_from_slice(&x.to_le_bytes());
        }
        GgufValue::I16(x) => {
            buf.extend_from_slice(&3u32.to_le_bytes());
            buf.extend_from_slice(&x.to_le_bytes());
        }
        GgufValue::U32(x) => {
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&x.to_le_bytes());
        }
        GgufValue::I32(x) => {
            buf.extend_from_slice(&5u32.to_le_bytes());
            buf.extend_from_slice(&x.to_le_bytes());
        }
        GgufValue::F32(x) => {
            buf.extend_from_slice(&6u32.to_le_bytes());
            buf.extend_from_slice(&x.to_le_bytes());
        }
        GgufValue::Bool(x) => {
            buf.extend_from_slice(&7u32.to_le_bytes());
            buf.push(u8::from(*x));
        }
        GgufValue::String(s) => {
            buf.extend_from_slice(&8u32.to_le_bytes());
            write_gguf_str(buf, s);
        }
        GgufValue::Array(items) => {
            buf.extend_from_slice(&9u32.to_le_bytes());
            let elem_ty = items.first().map(gguf_type_tag).unwrap_or(8);
            buf.extend_from_slice(&elem_ty.to_le_bytes());
            buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for item in items {
                write_gguf_val_payload(buf, item);
            }
        }
        GgufValue::U64(x) => {
            buf.extend_from_slice(&10u32.to_le_bytes());
            buf.extend_from_slice(&x.to_le_bytes());
        }
        GgufValue::I64(x) => {
            buf.extend_from_slice(&11u32.to_le_bytes());
            buf.extend_from_slice(&x.to_le_bytes());
        }
        GgufValue::F64(x) => {
            buf.extend_from_slice(&12u32.to_le_bytes());
            buf.extend_from_slice(&x.to_le_bytes());
        }
    }
}

fn gguf_type_tag(v: &GgufValue) -> u32 {
    match v {
        GgufValue::U8(_) => 0,
        GgufValue::I8(_) => 1,
        GgufValue::U16(_) => 2,
        GgufValue::I16(_) => 3,
        GgufValue::U32(_) => 4,
        GgufValue::I32(_) => 5,
        GgufValue::F32(_) => 6,
        GgufValue::Bool(_) => 7,
        GgufValue::String(_) => 8,
        GgufValue::Array(_) => 9,
        GgufValue::U64(_) => 10,
        GgufValue::I64(_) => 11,
        GgufValue::F64(_) => 12,
    }
}

fn write_gguf_val_payload(buf: &mut Vec<u8>, v: &GgufValue) {
    match v {
        GgufValue::U8(x) => buf.push(*x),
        GgufValue::I8(x) => buf.push(*x as u8),
        GgufValue::U16(x) => buf.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I16(x) => buf.extend_from_slice(&x.to_le_bytes()),
        GgufValue::U32(x) => buf.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I32(x) => buf.extend_from_slice(&x.to_le_bytes()),
        GgufValue::F32(x) => buf.extend_from_slice(&x.to_le_bytes()),
        GgufValue::Bool(x) => buf.push(u8::from(*x)),
        GgufValue::String(s) => write_gguf_str(buf, s),
        GgufValue::U64(x) => buf.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I64(x) => buf.extend_from_slice(&x.to_le_bytes()),
        GgufValue::F64(x) => buf.extend_from_slice(&x.to_le_bytes()),
        GgufValue::Array(_) => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gguf_write_and_parse_roundtrip() {
        let tmp = std::env::temp_dir().join("gravel_gguf_test.gguf");
        let mut w = GgufWriter::new();
        w.add_kv("general.architecture", GgufValue::String("inkling2_loop".into()));
        w.add_kv("general.name", GgufValue::String("Inkling-2-Mini-Uncensored-Test".into()));
        w.add_kv("inkling2_loop.block_count", GgufValue::U32(24));
        w.add_kv("inkling2_loop.expert_count", GgufValue::U32(128));
        w.add_tensor(
            "blk.0.ffn_gate_exps.weight",
            vec![64, 16],
            41, // NVFP4
            vec![0x55; 576],
        );
        w.write_to_file(&tmp).unwrap();

        let parsed = GgufFile::open(&tmp).unwrap();
        assert_eq!(parsed.architecture(), Some("inkling2_loop"));
        assert_eq!(parsed.arch_u64("block_count"), Some(24));
        assert_eq!(parsed.arch_u64("expert_count"), Some(128));
        let t = parsed.tensors.get("blk.0.ffn_gate_exps.weight").unwrap();
        assert_eq!(t.dtype, DType::NVFP4);
        assert_eq!(t.dims, vec![64, 16]);
        let _ = std::fs::remove_file(&tmp);
    }
}
