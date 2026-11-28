//! Reading weights: GGUF (Q8_0 tensors stay in the file's bytes, nothing is copied) or
//! safetensors (F32, F16 or BF16; matrices quantized to Q8_0 while loading, on request).

use crate::gguf::should_quantize;
use crate::q8::{self, Q8View};
use crate::{Error, Result};
use candle_core::quantized::GgmlDType;
use candle_core::quantized::gguf_file::Content;
use candle_core::{Device, Tensor};
use half::{bf16, f16};
use std::collections::HashMap;

/// Bytes owning the Q8_0 blocks of a model.
pub(crate) type Store = Box<dyn AsRef<[u8]>>;

/// A Q8_0 matrix inside the store.
#[derive(Clone, Copy, Debug)]
pub(crate) struct QMat {
    offset: usize,
    pub rows: usize,
    pub cols: usize,
}

impl QMat {
    pub fn view<'a>(&self, store: &'a [u8]) -> Q8View<'a> {
        Q8View::new(
            &store[self.offset..self.offset + q8::bytes_for(self.rows, self.cols)],
            self.rows,
            self.cols,
        )
        .expect("checked at load")
    }

    fn dequantize(&self, store: &[u8]) -> Result<Tensor> {
        let mut out = vec![0f32; self.rows * self.cols];
        q8::dequantize_row(self.view(store).bytes(), &mut out);
        Ok(Tensor::from_vec(out, (self.rows, self.cols), &Device::Cpu)?)
    }
}

/// A matrix used by a product or a lookup: Q8_0 in the store, or dense `f32`.
pub(crate) enum Mat {
    Q8(QMat),
    F32(Tensor),
}

impl Mat {
    pub fn rows(&self) -> usize {
        match self {
            Mat::Q8(q) => q.rows,
            Mat::F32(t) => t.dims()[0],
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Mat::Q8(q) => q.cols,
            Mat::F32(t) => t.dims()[1],
        }
    }
}

/// File format of the weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// GGUF (as written by `semantic-atlas-convert`, or any file with F32 / F16 / Q8_0 tensors).
    Gguf,
    /// Hugging Face safetensors.
    Safetensors,
}

/// All tensors of a file, taken one by one by the model constructors.
pub(crate) struct Weights {
    pub store: Store,
    pub format: Format,
    q8: HashMap<String, QMat>,
    dense: HashMap<String, Tensor>,
    pub metadata: Vec<(String, String)>,
    /// Matrices given as f32 to `matrix(.., embedding: false)` are dequantized (f32 products).
    pub f32_linear: bool,
    /// Bytes of the dense tensors handed out so far.
    pub dense_taken: usize,
}

const PREFIXES: [&str; 3] = ["", "bert.", "model."];

impl Weights {
    pub fn load(bytes: Store, quantize: bool, f32_linear: bool) -> Result<Self> {
        let data = (*bytes).as_ref();
        if data.starts_with(b"GGUF") {
            Self::gguf(bytes, f32_linear)
        } else {
            Self::safetensors(data, quantize, f32_linear)
        }
    }

    fn gguf(bytes: Store, f32_linear: bool) -> Result<Self> {
        let data = (*bytes).as_ref();
        let mut cursor = std::io::Cursor::new(data);
        let content = Content::read(&mut cursor).map_err(|e| Error::new(format!("GGUF: {e}")))?;
        let mut q8 = HashMap::new();
        let mut dense = HashMap::new();
        for (name, info) in &content.tensor_infos {
            let dims = info.shape.dims();
            if info.ggml_dtype == GgmlDType::Q8_0 {
                if dims.len() != 2 {
                    return Err(Error::new(format!(
                        "GGUF: Q8_0 tensor {name} is not a matrix"
                    )));
                }
                let offset = usize::try_from(content.tensor_data_offset + info.offset)
                    .map_err(|_| Error::new("GGUF: offset out of range"))?;
                let (rows, cols) = (dims[0], dims[1]);
                let end = offset.checked_add(q8::bytes_for(rows, cols));
                if !cols.is_multiple_of(q8::BLOCK) || end.is_none_or(|e| e > data.len()) {
                    return Err(Error::new(format!(
                        "GGUF: tensor {name} is truncated or malformed"
                    )));
                }
                q8.insert(name.clone(), QMat { offset, rows, cols });
            } else if matches!(
                info.ggml_dtype,
                GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16
            ) {
                let t = content
                    .tensor(&mut cursor, name, &Device::Cpu)?
                    .dequantize(&Device::Cpu)?;
                dense.insert(name.clone(), t);
            } else {
                return Err(Error::new(format!(
                    "GGUF: tensor {name} has unsupported type {:?}",
                    info.ggml_dtype
                )));
            }
        }
        let metadata = crate::gguf::metadata_of(&content);
        Ok(Self {
            store: bytes,
            format: Format::Gguf,
            q8,
            dense,
            metadata,
            f32_linear,
            dense_taken: 0,
        })
    }

    fn safetensors(data: &[u8], quantize: bool, f32_linear: bool) -> Result<Self> {
        let st = safetensors::SafeTensors::deserialize(data)
            .map_err(|e| Error::new(format!("not a GGUF or safetensors file ({e})")))?;
        let mut names: Vec<String> = st.names().into_iter().map(str::to_owned).collect();
        names.sort();
        let mut store = Vec::new();
        let mut q8 = HashMap::new();
        let mut dense = HashMap::new();
        for name in names {
            let view = st
                .tensor(&name)
                .map_err(|e| Error::new(format!("safetensors: {e}")))?;
            let Some(values) = decode_f32(view.dtype(), view.data()) else {
                continue; // integer buffers such as BERT's position_ids
            };
            let dims = view.shape().to_vec();
            if values.len() != dims.iter().product::<usize>() {
                return Err(Error::new(format!(
                    "safetensors: tensor {name} has a wrong size"
                )));
            }
            if quantize && should_quantize(&name, &dims) {
                let offset = store.len();
                for row in values.chunks_exact(dims[1]) {
                    q8::quantize_row(row, &mut store);
                }
                q8.insert(
                    name,
                    QMat {
                        offset,
                        rows: dims[0],
                        cols: dims[1],
                    },
                );
            } else {
                dense.insert(name, Tensor::from_vec(values, dims, &Device::Cpu)?);
            }
        }
        Ok(Self {
            store: Box::new(store),
            format: Format::Safetensors,
            q8,
            dense,
            metadata: Vec::new(),
            f32_linear,
            dense_taken: 0,
        })
    }

    fn key(&self, name: &str) -> Option<String> {
        PREFIXES
            .iter()
            .map(|p| format!("{p}{name}"))
            .find(|k| self.q8.contains_key(k) || self.dense.contains_key(k))
    }

    /// Rows and columns of a matrix, if present.
    pub fn dims(&self, name: &str) -> Option<(usize, usize)> {
        let key = self.key(name)?;
        if let Some(q) = self.q8.get(&key) {
            return Some((q.rows, q.cols));
        }
        let d = self.dense.get(&key)?.dims().to_vec();
        (d.len() == 2).then(|| (d[0], d[1]))
    }

    pub fn has(&self, name: &str) -> bool {
        self.key(name).is_some()
    }

    /// Value of a metadata key (GGUF only).
    pub fn meta(&self, key: &str) -> Option<&str> {
        self.metadata
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    /// A dense tensor, as `f32`.
    pub fn tensor(&mut self, name: &str) -> Result<Tensor> {
        let key = self
            .key(name)
            .ok_or_else(|| Error::new(format!("missing tensor {name}")))?;
        let t = match self.dense.remove(&key) {
            Some(t) => t,
            None => self
                .q8
                .remove(&key)
                .expect("key exists")
                .dequantize((*self.store).as_ref())?,
        };
        self.dense_taken += t.elem_count() * 4;
        Ok(t)
    }

    /// A matrix for a product (`embedding == false`) or a lookup table, with `rows x cols`.
    pub fn matrix(&mut self, name: &str, rows: usize, cols: usize, embedding: bool) -> Result<Mat> {
        let key = self
            .key(name)
            .ok_or_else(|| Error::new(format!("missing tensor {name}")))?;
        let m = if let Some(q) = self.q8.remove(&key) {
            if self.f32_linear && !embedding {
                Mat::F32(q.dequantize((*self.store).as_ref())?)
            } else {
                Mat::Q8(q)
            }
        } else {
            Mat::F32(self.dense.remove(&key).expect("key exists"))
        };
        if let Mat::F32(t) = &m {
            self.dense_taken += t.elem_count() * 4;
        }
        if (m.rows(), m.cols()) != (rows, cols) {
            return Err(Error::new(format!(
                "tensor {name} is {} x {}, expected {rows} x {cols}",
                m.rows(),
                m.cols()
            )));
        }
        Ok(m)
    }

    /// Bytes of the store (the GGUF file, or the Q8_0 blocks quantized at load).
    pub fn store_bytes(&self) -> usize {
        (*self.store).as_ref().len()
    }
}

/// Values of a safetensors buffer of floats (F32, F16 or BF16) as `f32`; `None` for other types.
#[must_use]
pub fn decode_f32(dtype: safetensors::Dtype, data: &[u8]) -> Option<Vec<f32>> {
    use safetensors::Dtype;
    Some(match dtype {
        Dtype::F32 => data
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        Dtype::F16 => data
            .chunks_exact(2)
            .map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32())
            .collect(),
        Dtype::BF16 => data
            .chunks_exact(2)
            .map(|b| bf16::from_le_bytes([b[0], b[1]]).to_f32())
            .collect(),
        _ => return None,
    })
}
