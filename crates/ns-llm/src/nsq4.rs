use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

pub use ns_kernels::mmap_buf::{MappedFile, PodWeight, WeightBuf};
use ns_kernels::mmap_buf::slice_as_bytes;
use ns_kernels::{Q4_BLOCK_SIZE, Q4Block};
use serde::{Deserialize, Serialize};

use crate::error::LlmError;
use crate::rwkv7::Rwkv7Config;

const MAGIC: [u8; 8] = *b"NSQ4\0\0\0\0";
const VERSION: u32 = 1;
const HEADER_BYTES: usize = 24;
const ALIGN: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Nsq4TensorKind {
    F32,
    W8,
    Q4,
    SparseColW8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Nsq4TensorEntry {
    pub kind: Nsq4TensorKind,
    pub out_dim: usize,
    pub in_dim: usize,
    #[serde(default)]
    pub blocks_per_row: usize,
    pub data_offset: u64,
    pub data_bytes: u64,
    #[serde(default)]
    pub scales_offset: u64,
    #[serde(default)]
    pub scales_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Nsq4Manifest {
    pub q4_block_size: usize,
    pub q4_block_bytes: usize,
    pub config: Rwkv7Config,
    pub vocab_offset: u64,
    pub vocab_bytes: u64,
    pub tensors: BTreeMap<String, Nsq4TensorEntry>,
}

const fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

/// Escritor de `.nsq4` em 2 passos (planeja offsets em memória e escreve direto no disco sem clonar pesos).
pub struct Nsq4Writer<'a> {
    config: Rwkv7Config,
    vocab_bin: &'a [u8],
    items: Vec<PendingTensor<'a>>,
}

struct PendingTensor<'a> {
    name: String,
    kind: Nsq4TensorKind,
    out_dim: usize,
    in_dim: usize,
    blocks_per_row: usize,
    data: &'a [u8],
    scales: &'a [u8],
}

impl<'a> Nsq4Writer<'a> {
    #[must_use]
    pub fn new(config: Rwkv7Config, vocab_bin: &'a [u8]) -> Self {
        Self {
            config,
            vocab_bin,
            items: Vec::with_capacity(512),
        }
    }

    pub fn push_f32(&mut self, name: impl Into<String>, slice: &'a [f32]) {
        self.items.push(PendingTensor {
            name: name.into(),
            kind: Nsq4TensorKind::F32,
            out_dim: slice.len(),
            in_dim: 1,
            blocks_per_row: 0,
            data: slice_as_bytes(slice),
            scales: &[],
        });
    }

    pub fn push_w8(
        &mut self,
        name: impl Into<String>,
        out_dim: usize,
        in_dim: usize,
        data: &'a WeightBuf<i8>,
        scales: &'a WeightBuf<f32>,
    ) {
        self.items.push(PendingTensor {
            name: name.into(),
            kind: Nsq4TensorKind::W8,
            out_dim,
            in_dim,
            blocks_per_row: 0,
            data: data.as_raw_bytes(),
            scales: scales.as_raw_bytes(),
        });
    }

    pub fn push_q4(
        &mut self,
        name: impl Into<String>,
        out_dim: usize,
        in_dim: usize,
        blocks_per_row: usize,
        blocks: &'a WeightBuf<Q4Block>,
    ) {
        self.items.push(PendingTensor {
            name: name.into(),
            kind: Nsq4TensorKind::Q4,
            out_dim,
            in_dim,
            blocks_per_row,
            data: blocks.as_raw_bytes(),
            scales: &[],
        });
    }

    pub fn push_sparse_col_w8(
        &mut self,
        name: impl Into<String>,
        out_dim: usize,
        in_dim: usize,
        cols_q: &'a WeightBuf<i8>,
        col_scales: &'a WeightBuf<f32>,
    ) {
        self.items.push(PendingTensor {
            name: name.into(),
            kind: Nsq4TensorKind::SparseColW8,
            out_dim,
            in_dim,
            blocks_per_row: 0,
            data: cols_q.as_raw_bytes(),
            scales: col_scales.as_raw_bytes(),
        });
    }

    /// Grava o arquivo `.nsq4` completo em `path`.
    ///
    /// # Errors
    /// Retorna [`LlmError::ModelLoad`] em caso de erro de serialização ou I/O.
    pub fn write_to_file(self, path: impl AsRef<Path>) -> Result<(), LlmError> {
        if !cfg!(target_endian = "little") {
            return Err(LlmError::ModelLoad(
                "nsq4 writer requires a little-endian host".to_owned(),
            ));
        }

        let mut rel_cursor = 0_usize;
        let vocab_rel = rel_cursor;
        rel_cursor = align_up(rel_cursor + self.vocab_bin.len(), ALIGN);

        let mut rel_entries = BTreeMap::new();
        for item in &self.items {
            let data_rel = rel_cursor;
            rel_cursor = align_up(rel_cursor + item.data.len(), ALIGN);

            let (scales_rel, scales_bytes) = if item.scales.is_empty() {
                (0_usize, 0_usize)
            } else {
                let s_off = rel_cursor;
                rel_cursor = align_up(rel_cursor + item.scales.len(), ALIGN);
                (s_off, item.scales.len())
            };

            rel_entries.insert(
                item.name.clone(),
                Nsq4TensorEntry {
                    kind: item.kind,
                    out_dim: item.out_dim,
                    in_dim: item.in_dim,
                    blocks_per_row: item.blocks_per_row,
                    data_offset: u64::try_from(data_rel)
                        .map_err(|e| LlmError::ModelLoad(e.to_string()))?,
                    data_bytes: u64::try_from(item.data.len())
                        .map_err(|e| LlmError::ModelLoad(e.to_string()))?,
                    scales_offset: u64::try_from(scales_rel)
                        .map_err(|e| LlmError::ModelLoad(e.to_string()))?,
                    scales_bytes: u64::try_from(scales_bytes)
                        .map_err(|e| LlmError::ModelLoad(e.to_string()))?,
                },
            );
        }

        let mut payload_base = 0_usize;
        let mut manifest_bytes = Vec::new();
        for _ in 0..4 {
            let mut abs_tensors = rel_entries.clone();
            let base_u64 = u64::try_from(payload_base)
                .map_err(|e| LlmError::ModelLoad(e.to_string()))?;
            for entry in abs_tensors.values_mut() {
                entry.data_offset += base_u64;
                if entry.scales_bytes > 0 {
                    entry.scales_offset += base_u64;
                }
            }
            let manifest = Nsq4Manifest {
                q4_block_size: Q4_BLOCK_SIZE,
                q4_block_bytes: std::mem::size_of::<Q4Block>(),
                config: self.config.clone(),
                vocab_offset: base_u64 + vocab_rel as u64,
                vocab_bytes: u64::try_from(self.vocab_bin.len())
                    .map_err(|e| LlmError::ModelLoad(e.to_string()))?,
                tensors: abs_tensors,
            };
            manifest_bytes = serde_json::to_vec(&manifest)
                .map_err(|e| LlmError::ModelLoad(format!("serialize nsq4 manifest: {e}")))?;
            let next_base = align_up(HEADER_BYTES + manifest_bytes.len(), ALIGN);
            if next_base == payload_base {
                break;
            }
            payload_base = next_base;
        }

        let file = File::create(path.as_ref())
            .map_err(|e| LlmError::ModelLoad(format!("create nsq4 file: {e}")))?;
        let mut w = BufWriter::with_capacity(4 * 1024 * 1024, file);
        let zeros = [0_u8; ALIGN];

        let mut written = 0_usize;
        let write_all_tracked = |w: &mut BufWriter<File>, written: &mut usize, bytes: &[u8]| {
            w.write_all(bytes)
                .map_err(|e| LlmError::ModelLoad(format!("write nsq4: {e}")))?;
            *written += bytes.len();
            Ok::<(), LlmError>(())
        };
        let pad_to_align = |w: &mut BufWriter<File>, written: &mut usize| {
            let rem = *written % ALIGN;
            if rem != 0 {
                let pad = ALIGN - rem;
                w.write_all(&zeros[..pad])
                    .map_err(|e| LlmError::ModelLoad(format!("pad nsq4: {e}")))?;
                *written += pad;
            }
            Ok::<(), LlmError>(())
        };

        let mlen_u64 = u64::try_from(manifest_bytes.len())
            .map_err(|e| LlmError::ModelLoad(e.to_string()))?;
        write_all_tracked(&mut w, &mut written, &MAGIC)?;
        write_all_tracked(&mut w, &mut written, &VERSION.to_le_bytes())?;
        write_all_tracked(&mut w, &mut written, &0_u32.to_le_bytes())?;
        write_all_tracked(&mut w, &mut written, &mlen_u64.to_le_bytes())?;
        write_all_tracked(&mut w, &mut written, &manifest_bytes)?;
        pad_to_align(&mut w, &mut written)?;
        debug_assert_eq!(written, payload_base);

        write_all_tracked(&mut w, &mut written, self.vocab_bin)?;
        pad_to_align(&mut w, &mut written)?;

        for item in &self.items {
            write_all_tracked(&mut w, &mut written, item.data)?;
            pad_to_align(&mut w, &mut written)?;
            if !item.scales.is_empty() {
                write_all_tracked(&mut w, &mut written, item.scales)?;
                pad_to_align(&mut w, &mut written)?;
            }
        }

        w.flush()
            .map_err(|e| LlmError::ModelLoad(format!("flush nsq4: {e}")))?;
        Ok(())
    }
}

/// Leitor zero-copy de `.nsq4` respaldado por `MappedFile`.
pub struct Nsq4Archive {
    file: MappedFile,
    manifest: Nsq4Manifest,
}

impl Nsq4Archive {
    /// Abre e mapeia um arquivo `.nsq4` em modo somente-leitura.
    ///
    /// # Errors
    /// Retorna [`LlmError::ModelLoad`] se o arquivo não existir, estiver corrompido ou incompatível.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, LlmError> {
        let file = MappedFile::open(path.as_ref()).map_err(|e| {
            LlmError::ModelLoad(format!("open/mmap nsq4 {}: {e}", path.as_ref().display()))
        })?;
        let raw = file.as_bytes();

        if raw.len() < HEADER_BYTES {
            return Err(LlmError::ModelLoad("nsq4 file too small".to_owned()));
        }
        if raw[0..8] != MAGIC {
            return Err(LlmError::ModelLoad("invalid nsq4 magic".to_owned()));
        }
        let version = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
        if version != VERSION {
            return Err(LlmError::ModelLoad(format!(
                "unsupported nsq4 version {version} (expected {VERSION})"
            )));
        }
        let manifest_len_u64 = u64::from_le_bytes([
            raw[16], raw[17], raw[18], raw[19], raw[20], raw[21], raw[22], raw[23],
        ]);
        let manifest_len = usize::try_from(manifest_len_u64)
            .map_err(|_| LlmError::ModelLoad("nsq4 manifest length overflow".to_owned()))?;
        let manifest_end = HEADER_BYTES
            .checked_add(manifest_len)
            .ok_or_else(|| LlmError::ModelLoad("nsq4 manifest end overflow".to_owned()))?;
        if manifest_end > raw.len() {
            return Err(LlmError::ModelLoad(
                "nsq4 manifest exceeds file length".to_owned(),
            ));
        }

        let manifest: Nsq4Manifest = serde_json::from_slice(&raw[HEADER_BYTES..manifest_end])
            .map_err(|e| LlmError::ModelLoad(format!("parse nsq4 manifest: {e}")))?;

        if manifest.q4_block_size != Q4_BLOCK_SIZE
            || manifest.q4_block_bytes != std::mem::size_of::<Q4Block>()
        {
            return Err(LlmError::ModelLoad(format!(
                "nsq4 Q4Block mismatch: file=({}, {}B), engine=({}, {}B)",
                manifest.q4_block_size,
                manifest.q4_block_bytes,
                Q4_BLOCK_SIZE,
                std::mem::size_of::<Q4Block>(),
            )));
        }

        Ok(Self { file, manifest })
    }

    #[must_use]
    pub const fn config(&self) -> &Rwkv7Config {
        &self.manifest.config
    }

    /// Fatia bruta do `vocab.bin` embutido no `.nsq4`.
    ///
    /// # Errors
    /// Retorna [`LlmError::ModelLoad`] se o range do vocabulário estiver fora do arquivo.
    pub fn vocab_bytes(&self) -> Result<&[u8], LlmError> {
        let off = usize::try_from(self.manifest.vocab_offset)
            .map_err(|_| LlmError::ModelLoad("vocab offset overflow".to_owned()))?;
        let len = usize::try_from(self.manifest.vocab_bytes)
            .map_err(|_| LlmError::ModelLoad("vocab len overflow".to_owned()))?;
        let end = off
            .checked_add(len)
            .ok_or_else(|| LlmError::ModelLoad("vocab end overflow".to_owned()))?;
        self.file
            .as_bytes()
            .get(off..end)
            .ok_or_else(|| LlmError::ModelLoad("vocab range out of bounds".to_owned()))
    }

    #[must_use]
    pub fn has_tensor(&self, name: &str) -> bool {
        self.manifest.tensors.contains_key(name)
    }

    /// Retorna o descritor de um tensor no manifesto.
    ///
    /// # Errors
    /// Retorna [`LlmError::ModelLoad`] se o tensor não existir.
    pub fn entry(&self, name: &str) -> Result<&Nsq4TensorEntry, LlmError> {
        self.manifest
            .tensors
            .get(name)
            .ok_or_else(|| LlmError::ModelLoad(format!("missing nsq4 tensor '{name}'")))
    }

    /// Mapeia um vetor `f32` zero-copy.
    ///
    /// # Errors
    /// Retorna [`LlmError::ModelLoad`] se tipo ou tamanho não baterem.
    pub fn load_f32(&self, name: &str, expected_len: usize) -> Result<WeightBuf<f32>, LlmError> {
        let e = self.entry(name)?;
        if e.kind != Nsq4TensorKind::F32 || e.out_dim != expected_len {
            return Err(LlmError::ModelLoad(format!(
                "nsq4 f32 tensor '{name}' mismatch: kind={:?} len={} expected={expected_len}",
                e.kind, e.out_dim
            )));
        }
        self.map_buf(e.data_offset, e.data_bytes)
    }

    /// Carrega um vetor `f32` pequeno para `Box<[f32]>` (norms, shifts, bias).
    ///
    /// # Errors
    /// Retorna [`LlmError::ModelLoad`] se tipo ou tamanho não baterem.
    pub fn load_f32_boxed(&self, name: &str, expected_len: usize) -> Result<Box<[f32]>, LlmError> {
        let buf = self.load_f32(name, expected_len)?;
        Ok(buf.as_slice().to_vec().into_boxed_slice())
    }

    /// Mapeia um range arbitrário do arquivo como `WeightBuf<T>`.
    ///
    /// # Errors
    /// Retorna [`LlmError::ModelLoad`] se o offset ou alinhamento forem inválidos.
    pub fn map_buf<T: PodWeight>(
        &self,
        offset: u64,
        byte_len: u64,
    ) -> Result<WeightBuf<T>, LlmError> {
        let off = usize::try_from(offset)
            .map_err(|_| LlmError::ModelLoad("offset overflow".to_owned()))?;
        let bytes = usize::try_from(byte_len)
            .map_err(|_| LlmError::ModelLoad("bytes overflow".to_owned()))?;
        self.file.map_buf(off, bytes).map_err(LlmError::ModelLoad)
    }
}
