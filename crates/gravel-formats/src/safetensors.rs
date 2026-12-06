use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use gravel_core::{DType, GravelError, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SafeTensorInfo {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub file_offset: u64,
    pub byte_size: u64,
    pub shard_index: usize,
}

/// Parsed single or sharded SafeTensors directory (native Hugging Face NVFP4 / MXFP8 / BF16 checkpoints).
#[derive(Debug, Clone)]
pub struct SafeTensorsModel {
    pub dir: PathBuf,
    pub config: Value,
    pub shards: Vec<PathBuf>,
    pub tensors: HashMap<String, SafeTensorInfo>,
    pub total_weight_bytes: u64,
}

impl SafeTensorsModel {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        let dir = if p.is_dir() {
            p.to_path_buf()
        } else {
            p.parent().unwrap_or_else(|| Path::new(".")).to_path_buf()
        };

        let config_path = dir.join("config.json");
        let config: Value = if config_path.exists() {
            let text = std::fs::read_to_string(&config_path)?;
            serde_json::from_str(&text)
                .map_err(|e| GravelError::InvalidFormat(format!("config.json: {e}")))?
        } else {
            Value::Object(Default::default())
        };

        let mut shards = Vec::new();
        if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
            shards.push(p.to_path_buf());
        } else {
            for entry in std::fs::read_dir(&dir)? {
                let entry = entry?;
                let ep = entry.path();
                if ep.extension().and_then(|e| e.to_str()) == Some("safetensors") {
                    shards.push(ep);
                }
            }
            shards.sort();
        }

        if shards.is_empty() {
            return Err(GravelError::ModelNotFound(format!(
                "no .safetensors files in {}",
                dir.display()
            )));
        }

        let mut tensors = HashMap::new();
        let mut total_weight_bytes = 0u64;

        for (idx, shard) in shards.iter().enumerate() {
            let parsed = parse_safetensors_header(shard, idx)?;
            for (name, info) in parsed {
                total_weight_bytes += info.byte_size;
                tensors.insert(name, info);
            }
        }

        Ok(Self {
            dir,
            config,
            shards,
            tensors,
            total_weight_bytes,
        })
    }

    pub fn model_type(&self) -> Option<&str> {
        self.config.get("model_type").and_then(Value::as_str)
    }
}

fn parse_safetensors_header(
    path: &Path,
    shard_index: usize,
) -> Result<HashMap<String, SafeTensorInfo>> {
    let mut f = File::open(path)?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len > 256 * 1024 * 1024 {
        return Err(GravelError::InvalidFormat(format!(
            "safetensors header too large: {header_len}"
        )));
    }
    let mut header_bytes = vec![0u8; header_len as usize];
    f.read_exact(&mut header_bytes)?;
    let header_json: Value = serde_json::from_slice(&header_bytes)
        .map_err(|e| GravelError::InvalidFormat(format!("safetensors JSON: {e}")))?;

    let data_base = 8 + header_len;
    let obj = header_json
        .as_object()
        .ok_or_else(|| GravelError::InvalidFormat("safetensors header not an object".into()))?;

    let mut out = HashMap::new();
    for (name, val) in obj {
        if name == "__metadata__" {
            continue;
        }
        let dtype_str = val.get("dtype").and_then(Value::as_str).unwrap_or("BF16");
        let dtype = DType::from_safetensors_dtype(dtype_str).unwrap_or(DType::BF16);
        let shape: Vec<usize> = val
            .get("shape")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_u64().map(|n| n as usize))
                    .collect()
            })
            .unwrap_or_default();
        let offsets = val
            .get("data_offsets")
            .and_then(Value::as_array)
            .ok_or_else(|| GravelError::InvalidFormat(format!("missing data_offsets on {name}")))?;
        let start = offsets.first().and_then(Value::as_u64).unwrap_or(0);
        let end = offsets.get(1).and_then(Value::as_u64).unwrap_or(start);

        out.insert(
            name.clone(),
            SafeTensorInfo {
                name: name.clone(),
                dtype,
                shape,
                file_offset: data_base + start,
                byte_size: end.saturating_sub(start),
                shard_index,
            },
        );
    }
    Ok(out)
}
