use llguidance::toktrie::TokenId;
use ns_core::models::QuantChoice;
#[cfg(test)]
use ns_kernels::Q3Block;
use ns_kernels::w8::{compute_w8_row_range, compute_w8_row_range_x4, dot_i8};
pub use ns_kernels::{Q4_BLOCK_SIZE, active_q4_backend};
use ns_kernels::{
    Q4Block, compute_q4_row_range, compute_q4_row_range_x4, compute_q4_selected_rows, dot_q4_row,
    f16_to_f32, f32_to_f16,
};
use rayon::prelude::*;
use safetensors::{Dtype, SafeTensors};

use crate::error::LlmError;
use crate::nsq4::{Nsq4Archive, Nsq4TensorKind, Nsq4Writer, WeightBuf};

/// Limite seguro para garantir ausência matemática de overflow em acumuladores `i32`:
/// `127 * 127 * 131_072 = 2_114_060_288 <= i32::MAX (2_147_483_647)`.
pub const MAX_QUANT_IN_DIM: usize = 131_072;

/// Máximo de blocos de entrada mantidos na stack sem alocação (`512 * 32 = 16.384` dims: cobre 0.1B, 1.5B e 2.9B+).
const MAX_STACK_Q4_BLOCKS: usize = 512;

/// Volume mínimo de multiplicações (`out_dim * in_dim`) para ativar o Rayon em `matvec_into`.
const PARALLEL_MATVEC_MIN_MACS: usize = 512 * 1024;
/// Linhas por tarefa do Rayon: agrupar reduz o overhead de agendamento por linha.
const PARALLEL_ROW_CHUNK: usize = 64;
const PARALLEL_SPARSE_THRESHOLD: usize = 1_024;
/// Acima de 2 MiB, ativa `PREFETCHNTA` no kernel SIMD para proteger o `Rwkv7State` na L3.
const NTA_PREFETCH_MIN_BYTES: usize = 2 * 1024 * 1024;

const Q4_MIXED_MIN_ELEMENTS: usize = 512 * 1024;
const Q4_LARGE_MIN_ELEMENTS: usize = 1024 * 1024;

/// Formato de quantização dos pesos lineares em RAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QuantFormat {
    /// 8-bit simétrico por linha (`i8` + 1 `f32` por linha).
    #[default]
    W8,
    /// 4-bit simétrico por bloco de 32 pesos (18 bytes por bloco: `f16` scale + 16 bytes empacotados).
    Q4,
}

impl QuantFormat {
    /// Lê a política padrão de `NS_WEIGHT_QUANT` (padrão: `QuantChoice::Q4Large`).
    #[must_use]
    pub fn policy_from_env() -> QuantChoice {
        std::env::var("NS_WEIGHT_QUANT")
            .ok()
            .and_then(|val| val.parse().ok())
            .unwrap_or(QuantChoice::Q4Large)
    }

    /// Converte a política do modelo (`QuantChoice`) no formato físico da matriz (`W8` ou `Q4`).
    #[must_use]
    pub const fn for_policy_and_shape(policy: QuantChoice, out_dim: usize, in_dim: usize) -> Self {
        let elements = out_dim.saturating_mul(in_dim);
        match policy {
            QuantChoice::W8 => Self::W8,
            QuantChoice::Q4All => Self::Q4,
            QuantChoice::Q4 => {
                if elements >= Q4_MIXED_MIN_ELEMENTS {
                    Self::Q4
                } else {
                    Self::W8
                }
            }
            QuantChoice::Q4Large => {
                if elements >= Q4_LARGE_MIN_ELEMENTS {
                    Self::Q4
                } else {
                    Self::W8
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
enum QuantizedStorage {
    W8 {
        data: WeightBuf<i8>,
        scales: WeightBuf<f32>,
    },
    Q4 {
        blocks: WeightBuf<Q4Block>,
        blocks_per_row: usize,
    },
}

/// Vetor de entrada já quantizado (W8 ou blocos Q8 para Q4), permitindo fatiar
/// uma [`QuantizedMatrix`] dentro de um `rayon::scope` externo com zero alocação.
#[derive(Debug, Clone)]
pub struct PreparedInput {
    q_data: Box<[i8]>,
    w8_scale: f32,
    q4_scales: Box<[f32]>,
    q4_bias: Box<[f32]>,
    all_zero: bool,
    prepared_format: Option<QuantFormat>,
    prepared_in_dim: usize,
}

impl PreparedInput {
    #[must_use]
    pub fn new(max_in_dim: usize) -> Self {
        let max_blocks = max_in_dim.div_ceil(Q4_BLOCK_SIZE).max(1);

        Self {
            q_data: vec![0_i8; max_in_dim].into_boxed_slice(),
            w8_scale: 0.0,
            q4_scales: vec![0.0_f32; max_blocks].into_boxed_slice(),
            q4_bias: vec![0.0_f32; max_blocks].into_boxed_slice(),
            all_zero: true,
            prepared_format: None,
            prepared_in_dim: 0,
        }
    }

    fn validate_for(&self, format: QuantFormat, in_dim: usize) {
        assert_eq!(
            self.prepared_format,
            Some(format),
            "PreparedInput format mismatch"
        );

        assert_eq!(
            self.prepared_in_dim, in_dim,
            "PreparedInput dimension mismatch"
        );

        assert!(
            self.q_data.len() >= in_dim,
            "PreparedInput q_data too small"
        );

        if format == QuantFormat::Q4 {
            let n_blk = in_dim.div_ceil(Q4_BLOCK_SIZE);

            assert!(
                self.q4_scales.len() >= n_blk,
                "PreparedInput q4_scales too small"
            );

            assert!(
                self.q4_bias.len() >= n_blk,
                "PreparedInput q4_bias too small"
            );
        }
    }
}

/// Matriz linear quantizada (`W8A8` ou `Q4A8` por bloco de 32 com kernel SIMD em `ns-kernels`).
#[derive(Debug, Clone)]
pub struct QuantizedMatrix {
    out_dim: usize,
    in_dim: usize,
    storage: QuantizedStorage,
}

impl QuantizedMatrix {
    /// Carrega uma matriz do `.safetensors` usando a política configurada em `NS_WEIGHT_QUANT`.
    ///
    /// # Errors
    ///
    /// Retorna [`LlmError::ModelLoad`] se o tensor estiver ausente, com shape/dtype inválido
    /// ou exceder [`MAX_QUANT_IN_DIM`].
    pub fn load_from_safetensors(
        st: &SafeTensors<'_>,
        name: &str,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Self, LlmError> {
        Self::load_from_safetensors_with_policy(
            st,
            name,
            out_dim,
            in_dim,
            QuantFormat::policy_from_env(),
        )
    }

    /// Carrega uma matriz do `.safetensors` aplicando explicitamente a política `QuantChoice`.
    ///
    /// # Errors
    ///
    /// Retorna [`LlmError::ModelLoad`] se o tensor estiver ausente, com shape/dtype inválido
    /// ou exceder [`MAX_QUANT_IN_DIM`].
    pub fn load_from_safetensors_with_policy(
        st: &SafeTensors<'_>,
        name: &str,
        out_dim: usize,
        in_dim: usize,
        policy: QuantChoice,
    ) -> Result<Self, LlmError> {
        let format = QuantFormat::for_policy_and_shape(policy, out_dim, in_dim);
        Self::load_from_safetensors_with_format(st, name, out_dim, in_dim, format)
    }

    /// Carrega uma matriz do `.safetensors` no formato explícito (`W8` ou `Q4`).
    ///
    /// # Errors
    ///
    /// Retorna [`LlmError::ModelLoad`] se o tensor estiver ausente, com shape/dtype inválido
    /// ou exceder [`MAX_QUANT_IN_DIM`].
    pub fn load_from_safetensors_with_format(
        st: &SafeTensors<'_>,
        name: &str,
        out_dim: usize,
        in_dim: usize,
        format: QuantFormat,
    ) -> Result<Self, LlmError> {
        if in_dim == 0 || out_dim == 0 || in_dim > MAX_QUANT_IN_DIM {
            return Err(LlmError::ModelLoad(format!(
                "invalid matrix dimensions [{out_dim}, {in_dim}] for '{name}'"
            )));
        }

        let q_name = format!("{name}.q");
        let s_name = format!("{name}.scale");

        if let (Ok(q_view), Ok(s_view)) = (st.tensor(&q_name), st.tensor(&s_name)) {
            if q_view.dtype() != Dtype::I8 || q_view.shape() != [out_dim, in_dim] {
                return Err(LlmError::ModelLoad(format!(
                    "tensor '{q_name}' must be I8 with shape [{out_dim}, {in_dim}]"
                )));
            }
            if s_view.dtype() != Dtype::F32 || s_view.shape() != [out_dim] {
                return Err(LlmError::ModelLoad(format!(
                    "tensor '{s_name}' must be F32 with shape [{out_dim}]"
                )));
            }

            let mut scales = Vec::with_capacity(out_dim);
            for &chunk in s_view.data().as_chunks::<4>().0 {
                scales.push(f32::from_le_bytes(chunk));
            }

            match format {
                QuantFormat::W8 => {
                    let data: Box<[i8]> = q_view
                        .data()
                        .iter()
                        .map(|&b| i8::from_ne_bytes([b]))
                        .collect::<Vec<i8>>()
                        .into_boxed_slice();
                    return Ok(Self {
                        out_dim,
                        in_dim,
                        storage: QuantizedStorage::W8 {
                            data: WeightBuf::from(data),
                            scales: WeightBuf::from(scales.into_boxed_slice()),
                        },
                    });
                }
                QuantFormat::Q4 => {
                    let blocks_per_row = in_dim.div_ceil(Q4_BLOCK_SIZE);
                    let total_blocks = out_dim.checked_mul(blocks_per_row).ok_or_else(|| {
                        LlmError::ModelLoad(format!("shape overflow for '{name}'"))
                    })?;
                    let mut blocks = Vec::with_capacity(total_blocks);
                    let q_bytes = q_view.data();
                    let mut row_f32 = vec![0.0_f32; in_dim];

                    for (row, &row_scale) in scales.iter().enumerate() {
                        let base = row * in_dim;
                        for (col, dst) in row_f32.iter_mut().enumerate() {
                            let q = i8::from_ne_bytes([q_bytes[base + col]]);
                            *dst = f32::from(q) * row_scale;
                        }
                        pack_row_q4(&row_f32, &mut blocks);
                    }

                    return Ok(Self {
                        out_dim,
                        in_dim,
                        storage: QuantizedStorage::Q4 {
                            blocks: WeightBuf::from(blocks.into_boxed_slice()),
                            blocks_per_row,
                        },
                    });
                }
            }
        }

        let view = st
            .tensor(name)
            .map_err(|err| LlmError::ModelLoad(format!("missing tensor '{name}': {err}")))?;
        if view.dtype() != Dtype::F32 || view.shape() != [out_dim, in_dim] {
            return Err(LlmError::ModelLoad(format!(
                "tensor '{name}' must be F32 with shape [{out_dim}, {in_dim}], got {:?} {:?}",
                view.dtype(),
                view.shape()
            )));
        }

        let total = out_dim
            .checked_mul(in_dim)
            .ok_or_else(|| LlmError::ModelLoad(format!("shape overflow for '{name}'")))?;

        let mut weights_f32 = Vec::with_capacity(total);
        for &chunk in view.data().as_chunks::<4>().0 {
            weights_f32.push(f32::from_le_bytes(chunk));
        }

        Self::from_f32_with_format(&weights_f32, out_dim, in_dim, format)
    }

    /// Quantiza uma matriz `f32` row-major em `W8` (`i8` + escala por linha).
    ///
    /// # Errors
    ///
    /// Retorna [`LlmError::ModelLoad`] se as dimensões não baterem com o slice ou excederem o limite.
    pub fn from_f32(weights: &[f32], out_dim: usize, in_dim: usize) -> Result<Self, LlmError> {
        Self::from_f32_with_format(weights, out_dim, in_dim, QuantFormat::W8)
    }

    /// Quantiza uma matriz `f32` row-major em `Q4` (4-bit por bloco de 32 com escala `f16`).
    ///
    /// # Errors
    ///
    /// Retorna [`LlmError::ModelLoad`] se as dimensões não baterem com o slice ou excederem o limite.
    pub fn from_f32_q4(weights: &[f32], out_dim: usize, in_dim: usize) -> Result<Self, LlmError> {
        Self::from_f32_with_format(weights, out_dim, in_dim, QuantFormat::Q4)
    }

    /// Quantiza uma matriz `f32` row-major no formato solicitado (`W8` ou `Q4`).
    ///
    /// # Errors
    ///
    /// Retorna [`LlmError::ModelLoad`] se as dimensões não baterem com o slice ou excederem o limite.
    pub fn from_f32_with_format(
        weights: &[f32],
        out_dim: usize,
        in_dim: usize,
        format: QuantFormat,
    ) -> Result<Self, LlmError> {
        let expected = out_dim
            .checked_mul(in_dim)
            .ok_or_else(|| LlmError::ModelLoad("matrix element count overflow".to_owned()))?;
        if out_dim == 0 || in_dim == 0 || in_dim > MAX_QUANT_IN_DIM || weights.len() != expected {
            return Err(LlmError::ModelLoad(format!(
                "invalid f32 buffer length {} for [{out_dim}, {in_dim}]",
                weights.len()
            )));
        }

        let storage = match format {
            QuantFormat::W8 => {
                let mut data = vec![0_i8; expected];
                let mut scales = vec![0.0_f32; out_dim];

                for (row, scale_slot) in scales.iter_mut().enumerate() {
                    let start = row * in_dim;
                    let src = &weights[start..start + in_dim];
                    let dst = &mut data[start..start + in_dim];
                    *scale_slot = quantize_slice_symmetric(src, dst);
                }

                QuantizedStorage::W8 {
                    data: WeightBuf::from(data.into_boxed_slice()),
                    scales: WeightBuf::from(scales.into_boxed_slice()),
                }
            }
            QuantFormat::Q4 => {
                let blocks_per_row = in_dim.div_ceil(Q4_BLOCK_SIZE);
                let total_blocks = out_dim
                    .checked_mul(blocks_per_row)
                    .ok_or_else(|| LlmError::ModelLoad("q4 block count overflow".to_owned()))?;
                let mut blocks = Vec::with_capacity(total_blocks);

                for row in 0..out_dim {
                    let start = row * in_dim;
                    pack_row_q4(&weights[start..start + in_dim], &mut blocks);
                }

                QuantizedStorage::Q4 {
                    blocks: WeightBuf::from(blocks.into_boxed_slice()),
                    blocks_per_row,
                }
            }
        };

        Ok(Self {
            out_dim,
            in_dim,
            storage,
        })
    }

    #[must_use]
    pub const fn format(&self) -> QuantFormat {
        match self.storage {
            QuantizedStorage::W8 { .. } => QuantFormat::W8,
            QuantizedStorage::Q4 { .. } => QuantFormat::Q4,
        }
    }

    #[must_use]
    pub fn weight_bytes(&self) -> usize {
        match &self.storage {
            QuantizedStorage::W8 { data, scales } => {
                data.len() + scales.len() * std::mem::size_of::<f32>()
            }
            QuantizedStorage::Q4 { blocks, .. } => blocks.len() * std::mem::size_of::<Q4Block>(),
        }
    }

    pub fn write_to_nsq4<'a>(&'a self, name: &str, writer: &mut Nsq4Writer<'a>) {
        match &self.storage {
            QuantizedStorage::W8 { data, scales } => {
                writer.push_w8(name, self.out_dim, self.in_dim, data, scales);
            }
            QuantizedStorage::Q4 {
                blocks,
                blocks_per_row,
            } => {
                writer.push_q4(name, self.out_dim, self.in_dim, *blocks_per_row, blocks);
            }
        }
    }

    /// Carrega uma matriz quantizada diretamente via `mmap` zero-copy de um arquivo `.nsq4`.
    ///
    /// # Errors
    /// Retorna [`LlmError::ModelLoad`] se o tensor não existir ou tiver shape/tipo incompatível.
    pub fn load_from_nsq4(
        archive: &Nsq4Archive,
        name: &str,
        expected_out: usize,
        expected_in: usize,
    ) -> Result<Self, LlmError> {
        let e = archive.entry(name)?;
        if e.out_dim != expected_out || e.in_dim != expected_in {
            return Err(LlmError::ModelLoad(format!(
                "nsq4 matrix '{name}' shape [{}, {}] != [{expected_out}, {expected_in}]",
                e.out_dim, e.in_dim
            )));
        }
        let storage = match e.kind {
            Nsq4TensorKind::W8 => QuantizedStorage::W8 {
                data: archive.map_buf(e.data_offset, e.data_bytes)?,
                scales: archive.map_buf(e.scales_offset, e.scales_bytes)?,
            },
            Nsq4TensorKind::Q4 => QuantizedStorage::Q4 {
                blocks: archive.map_buf(e.data_offset, e.data_bytes)?,
                blocks_per_row: e.blocks_per_row,
            },
            other => {
                return Err(LlmError::ModelLoad(format!(
                    "nsq4 matrix '{name}' has unexpected kind {other:?}"
                )));
            }
        };
        Ok(Self {
            out_dim: e.out_dim,
            in_dim: e.in_dim,
            storage,
        })
    }

    /// Bytes físicos de uma única linha na RAM (usado para contabilizar leituras esparsas).
    #[must_use]
    pub const fn row_stride_bytes(&self) -> usize {
        match &self.storage {
            QuantizedStorage::W8 { .. } => self.in_dim + std::mem::size_of::<f32>(),
            QuantizedStorage::Q4 { blocks_per_row, .. } => {
                *blocks_per_row * std::mem::size_of::<Q4Block>()
            }
        }
    }

    /// Avalia apenas as linhas com `scores[row] >= threshold` em fatias de `chunk_rows`,
    /// mantendo ordem crescente na RAM e disparando `on_chunk(cols, pre_acts, partial)`
    /// dentro da **mesma barreira Rayon**.
    ///
    /// Retorna `(used_chunks, total_rows_evaluated)`.
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_selected_fused_chunks<F>(
        &self,
        x: &[f32],
        q_input_scratch: &mut [i8],
        scores: &[f32],
        threshold: f32,
        chunk_rows: usize,
        partials: &mut [Box<[f32]>],
        on_chunk: F,
    ) -> (usize, usize)
    where
        F: Fn(&[usize], &[f32], &mut [f32]) + Sync,
    {
        const STACK_CAP: usize = 512;

        let chunk_rows = chunk_rows.max(1);
        let n_chunks = self.out_dim.div_ceil(chunk_rows);
        debug_assert_eq!(x.len(), self.in_dim);
        debug_assert_eq!(scores.len(), self.out_dim);
        debug_assert!(q_input_scratch.len() >= self.in_dim);
        debug_assert!(partials.len() >= n_chunks);

        let partials = &mut partials[..n_chunks];
        let in_dim = self.in_dim;
        let out_dim = self.out_dim;
        let use_parallel =
            n_chunks > 1 && out_dim.saturating_mul(in_dim) >= PARALLEL_MATVEC_MIN_MACS;
        let rows_evaluated = std::sync::atomic::AtomicUsize::new(0);

        match &self.storage {
            QuantizedStorage::W8 { data, scales } => {
                let qx = &mut q_input_scratch[..in_dim];
                let scale_x = quantize_slice_symmetric(x, qx);
                if scale_x == 0.0 {
                    return (0, 0);
                }
                let qx_ref: &[i8] = qx;

                let run_chunk = |(chunk_idx, partial): (usize, &mut Box<[f32]>)| {
                    let row0 = chunk_idx * chunk_rows;
                    let row1 = (row0 + chunk_rows).min(out_dim);
                    if chunk_rows <= STACK_CAP {
                        let mut sel_rows = [0_usize; STACK_CAP];
                        let mut sel_vals = [0.0_f32; STACK_CAP];
                        let mut len = 0_usize;
                        for (offset, &sc) in scores[row0..row1].iter().enumerate() {
                            if sc >= threshold {
                                let r = row0 + offset;
                                let start = r * in_dim;
                                let acc = dot_i8(&data[start..start + in_dim], qx_ref);
                                sel_rows[len] = r;
                                sel_vals[len] = (acc as f32) * (scales[r] * scale_x);
                                len += 1;
                            }
                        }
                        rows_evaluated.fetch_add(len, std::sync::atomic::Ordering::Relaxed);
                        on_chunk(&sel_rows[..len], &sel_vals[..len], partial);
                    } else {
                        let mut sel_rows = Vec::with_capacity(row1 - row0);
                        let mut sel_vals = Vec::with_capacity(row1 - row0);
                        for (offset, &sc) in scores[row0..row1].iter().enumerate() {
                            if sc >= threshold {
                                let r = row0 + offset;
                                let start = r * in_dim;
                                let acc = dot_i8(&data[start..start + in_dim], qx_ref);
                                sel_rows.push(r);
                                sel_vals.push((acc as f32) * (scales[r] * scale_x));
                            }
                        }
                        rows_evaluated
                            .fetch_add(sel_rows.len(), std::sync::atomic::Ordering::Relaxed);
                        on_chunk(&sel_rows, &sel_vals, partial);
                    }
                };

                if use_parallel {
                    partials.par_iter_mut().enumerate().for_each(run_chunk);
                } else {
                    partials.iter_mut().enumerate().for_each(run_chunk);
                }
                (
                    n_chunks,
                    rows_evaluated.load(std::sync::atomic::Ordering::Relaxed),
                )
            }
            QuantizedStorage::Q4 {
                blocks,
                blocks_per_row,
            } => {
                let qx = &mut q_input_scratch[..in_dim];
                let n_blk = *blocks_per_row;
                let use_nta = self.weight_bytes() >= NTA_PREFETCH_MIN_BYTES;

                with_quantized_q8_blocks(x, qx, n_blk, |qx_ref, x_scales, x_bias, all_zero| {
                    if all_zero {
                        return (0, 0);
                    }

                    let run_chunk = |(chunk_idx, partial): (usize, &mut Box<[f32]>)| {
                        let row0 = chunk_idx * chunk_rows;
                        let row1 = (row0 + chunk_rows).min(out_dim);
                        if chunk_rows <= STACK_CAP {
                            let mut sel_rows = [0_usize; STACK_CAP];
                            let mut sel_vals = [0.0_f32; STACK_CAP];
                            let mut len = 0_usize;
                            for (offset, &sc) in scores[row0..row1].iter().enumerate() {
                                if sc >= threshold {
                                    sel_rows[len] = row0 + offset;
                                    len += 1;
                                }
                            }
                            if len > 0 {
                                compute_q4_selected_rows(
                                    blocks,
                                    n_blk,
                                    &sel_rows[..len],
                                    &mut sel_vals[..len],
                                    qx_ref,
                                    x_scales,
                                    x_bias,
                                    in_dim,
                                    use_nta,
                                );
                            }
                            rows_evaluated.fetch_add(len, std::sync::atomic::Ordering::Relaxed);
                            on_chunk(&sel_rows[..len], &sel_vals[..len], partial);
                        } else {
                            let mut sel_rows = Vec::with_capacity(row1 - row0);
                            for (offset, &sc) in scores[row0..row1].iter().enumerate() {
                                if sc >= threshold {
                                    sel_rows.push(row0 + offset);
                                }
                            }
                            let mut sel_vals = vec![0.0_f32; sel_rows.len()];
                            if !sel_rows.is_empty() {
                                compute_q4_selected_rows(
                                    blocks,
                                    n_blk,
                                    &sel_rows,
                                    &mut sel_vals,
                                    qx_ref,
                                    x_scales,
                                    x_bias,
                                    in_dim,
                                    use_nta,
                                );
                            }
                            rows_evaluated
                                .fetch_add(sel_rows.len(), std::sync::atomic::Ordering::Relaxed);
                            on_chunk(&sel_rows, &sel_vals, partial);
                        }
                    };

                    if use_parallel {
                        partials.par_iter_mut().enumerate().for_each(run_chunk);
                    } else {
                        partials.iter_mut().enumerate().for_each(run_chunk);
                    }
                    (
                        n_chunks,
                        rows_evaluated.load(std::sync::atomic::Ordering::Relaxed),
                    )
                })
            }
        }
    }

    /// Calcula `out = W * x` sem alocar no heap (para `in_dim <= 8192`), reutilizando `q_input_scratch`.
    pub fn matvec_into(&self, x: &[f32], q_input_scratch: &mut [i8], out: &mut [f32]) {
        debug_assert_eq!(out.len(), self.out_dim);
        self.matvec_prefix_into(x, q_input_scratch, out);
        //debug_assert!(q_input_scratch.len() >= self.in_dim);

        match &self.storage {
            QuantizedStorage::W8 { data, scales } => {
                let qx = &mut q_input_scratch[..self.in_dim];
                let scale_x = quantize_slice_symmetric(x, qx);
                if scale_x == 0.0 {
                    out.fill(0.0);
                    return;
                }

                let qx_ref: &[i8] = qx;
                let in_dim = self.in_dim;

                if self.out_dim.saturating_mul(in_dim) >= PARALLEL_MATVEC_MIN_MACS {
                    out.par_chunks_mut(PARALLEL_ROW_CHUNK).enumerate().for_each(
                        |(chunk_idx, chunk)| {
                            let row0 = chunk_idx * PARALLEL_ROW_CHUNK;
                            compute_w8_row_range(
                                data, scales, in_dim, row0, chunk, qx_ref, scale_x,
                            );
                        },
                    );
                } else {
                    compute_w8_row_range(data, scales, in_dim, 0, out, qx_ref, scale_x);
                }
            }
            QuantizedStorage::Q4 {
                blocks,
                blocks_per_row,
            } => {
                let qx = &mut q_input_scratch[..self.in_dim];
                let n_blk = *blocks_per_row;
                let in_dim = self.in_dim;
                let use_nta = self.weight_bytes() >= NTA_PREFETCH_MIN_BYTES;

                with_quantized_q8_blocks(x, qx, n_blk, |qx_ref, x_scales, x_bias, all_zero| {
                    if all_zero {
                        out.fill(0.0);
                        return;
                    }

                    if self.out_dim.saturating_mul(in_dim) >= PARALLEL_MATVEC_MIN_MACS {
                        out.par_chunks_mut(PARALLEL_ROW_CHUNK).enumerate().for_each(
                            |(chunk_idx, chunk)| {
                                let row0 = chunk_idx * PARALLEL_ROW_CHUNK;
                                compute_q4_row_range(
                                    blocks, n_blk, row0, chunk, qx_ref, x_scales, x_bias, in_dim,
                                    use_nta,
                                );
                            },
                        );
                    } else {
                        compute_q4_row_range(
                            blocks, n_blk, 0, out, qx_ref, x_scales, x_bias, in_dim, use_nta,
                        );
                    }
                });
            }
        }
    }

    /// Calcula `outs[k] = W * xs[k]` para **4 trajetórias simultâneas (`M × 4`)**
    /// lendo os pesos da matriz **uma única vez da RAM** (base do Best-of-N sem custo extra de banda).
    pub fn matmul4_into(&self, xs: [&[f32]; 4], q_inputs: [&mut [i8]; 4], outs: [&mut [f32]; 4]) {
        let in_dim = self.in_dim;
        debug_assert!(xs.iter().all(|x| x.len() == in_dim));
        debug_assert!(outs.iter().all(|o| o.len() == self.out_dim));
        debug_assert!(q_inputs.iter().all(|q| q.len() >= in_dim));

        let [q0, q1, q2, q3] = q_inputs;
        let q0 = &mut q0[..in_dim];
        let q1 = &mut q1[..in_dim];
        let q2 = &mut q2[..in_dim];
        let q3 = &mut q3[..in_dim];

        match &self.storage {
            QuantizedStorage::W8 { data, scales } => {
                let s0 = quantize_slice_symmetric(xs[0], q0);
                let s1 = quantize_slice_symmetric(xs[1], q1);
                let s2 = quantize_slice_symmetric(xs[2], q2);
                let s3 = quantize_slice_symmetric(xs[3], q3);

                if s0 == 0.0 && s1 == 0.0 && s2 == 0.0 && s3 == 0.0 {
                    for out in outs {
                        out.fill(0.0);
                    }
                    return;
                }

                let qx0: &[i8] = q0;
                let qx1: &[i8] = q1;
                let qx2: &[i8] = q2;
                let qx3: &[i8] = q3;
                let [out0, out1, out2, out3] = outs;

                if self.out_dim.saturating_mul(in_dim).saturating_mul(4) >= PARALLEL_MATVEC_MIN_MACS
                {
                    (
                        out0.par_chunks_mut(PARALLEL_ROW_CHUNK),
                        out1.par_chunks_mut(PARALLEL_ROW_CHUNK),
                        out2.par_chunks_mut(PARALLEL_ROW_CHUNK),
                        out3.par_chunks_mut(PARALLEL_ROW_CHUNK),
                    )
                        .into_par_iter()
                        .enumerate()
                        .for_each(|(chunk_idx, (c0, c1, c2, c3))| {
                            let row0 = chunk_idx * PARALLEL_ROW_CHUNK;
                            compute_w8_row_range_x4(
                                data,
                                scales,
                                in_dim,
                                row0,
                                [c0, c1, c2, c3],
                                [qx0, qx1, qx2, qx3],
                                [s0, s1, s2, s3],
                            );
                        });
                } else {
                    compute_w8_row_range_x4(
                        data,
                        scales,
                        in_dim,
                        0,
                        [out0, out1, out2, out3],
                        [qx0, qx1, qx2, qx3],
                        [s0, s1, s2, s3],
                    );
                }
            }
            QuantizedStorage::Q4 {
                blocks,
                blocks_per_row,
            } => {
                let n_blk = *blocks_per_row;
                let use_nta = self.weight_bytes() >= NTA_PREFETCH_MIN_BYTES;

                with_quantized_q8_blocks_x4(
                    xs,
                    [q0, q1, q2, q3],
                    n_blk,
                    |qx_refs, x_scales, x_bias, all_zero| {
                        if all_zero.iter().all(|&z| z) {
                            for out in outs {
                                out.fill(0.0);
                            }
                            return;
                        }

                        let [out0, out1, out2, out3] = outs;
                        if self.out_dim.saturating_mul(in_dim).saturating_mul(4)
                            >= PARALLEL_MATVEC_MIN_MACS
                        {
                            (
                                out0.par_chunks_mut(PARALLEL_ROW_CHUNK),
                                out1.par_chunks_mut(PARALLEL_ROW_CHUNK),
                                out2.par_chunks_mut(PARALLEL_ROW_CHUNK),
                                out3.par_chunks_mut(PARALLEL_ROW_CHUNK),
                            )
                                .into_par_iter()
                                .enumerate()
                                .for_each(
                                    |(chunk_idx, (c0, c1, c2, c3))| {
                                        let row0 = chunk_idx * PARALLEL_ROW_CHUNK;
                                        compute_q4_row_range_x4(
                                            blocks,
                                            n_blk,
                                            row0,
                                            [c0, c1, c2, c3],
                                            qx_refs,
                                            x_scales,
                                            x_bias,
                                            in_dim,
                                            use_nta,
                                        );
                                    },
                                );
                        } else {
                            compute_q4_row_range_x4(
                                blocks,
                                n_blk,
                                0,
                                [out0, out1, out2, out3],
                                qx_refs,
                                x_scales,
                                x_bias,
                                in_dim,
                                use_nta,
                            );
                        }
                    },
                );
            }
        }
    }

    /// Calcula `out = W * x` em fatias de `chunk_rows` linhas e executa
    /// `on_chunk(row0, chunk_out, partial)` dentro da **mesma barreira Rayon**
    /// (zero sincronização extra entre `cm.key` e `cm.value`).
    ///
    /// Retorna quantas fatias de `partials` foram preenchidas (`0` se `x` for todo nulo).
    pub fn matvec_fused_chunks<F>(
        &self,
        x: &[f32],
        q_input_scratch: &mut [i8],
        out: &mut [f32],
        chunk_rows: usize,
        partials: &mut [Box<[f32]>],
        on_chunk: F,
    ) -> usize
    where
        F: Fn(usize, &[f32], &mut [f32]) + Sync,
    {
        let chunk_rows = chunk_rows.max(1);
        let n_chunks = self.out_dim.div_ceil(chunk_rows);
        debug_assert_eq!(x.len(), self.in_dim);
        debug_assert_eq!(out.len(), self.out_dim);
        debug_assert!(q_input_scratch.len() >= self.in_dim);
        debug_assert!(partials.len() >= n_chunks);

        let partials = &mut partials[..n_chunks];
        let in_dim = self.in_dim;
        let use_parallel =
            n_chunks > 1 && self.out_dim.saturating_mul(in_dim) >= PARALLEL_MATVEC_MIN_MACS;

        match &self.storage {
            QuantizedStorage::W8 { data, scales } => {
                let qx = &mut q_input_scratch[..in_dim];
                let scale_x = quantize_slice_symmetric(x, qx);
                if scale_x == 0.0 {
                    return 0;
                }
                let qx_ref: &[i8] = qx;

                let run_chunk =
                    |(chunk_idx, (chunk, partial)): (usize, (&mut [f32], &mut Box<[f32]>))| {
                        let row0 = chunk_idx * chunk_rows;
                        compute_w8_row_range(data, scales, in_dim, row0, chunk, qx_ref, scale_x);
                        on_chunk(row0, chunk, partial);
                    };

                if use_parallel {
                    out.par_chunks_mut(chunk_rows)
                        .zip(partials.par_iter_mut())
                        .enumerate()
                        .for_each(run_chunk);
                } else {
                    out.chunks_mut(chunk_rows)
                        .zip(partials.iter_mut())
                        .enumerate()
                        .for_each(run_chunk);
                }
                n_chunks
            }
            QuantizedStorage::Q4 {
                blocks,
                blocks_per_row,
            } => {
                let qx = &mut q_input_scratch[..in_dim];
                let n_blk = *blocks_per_row;
                let use_nta = self.weight_bytes() >= NTA_PREFETCH_MIN_BYTES;

                with_quantized_q8_blocks(x, qx, n_blk, |qx_ref, x_scales, x_bias, all_zero| {
                    if all_zero {
                        return 0;
                    }

                    let run_chunk =
                        |(chunk_idx, (chunk, partial)): (usize, (&mut [f32], &mut Box<[f32]>))| {
                            let row0 = chunk_idx * chunk_rows;
                            compute_q4_row_range(
                                blocks, n_blk, row0, chunk, qx_ref, x_scales, x_bias, in_dim,
                                use_nta,
                            );
                            on_chunk(row0, chunk, partial);
                        };

                    if use_parallel {
                        out.par_chunks_mut(chunk_rows)
                            .zip(partials.par_iter_mut())
                            .enumerate()
                            .for_each(run_chunk);
                    } else {
                        out.chunks_mut(chunk_rows)
                            .zip(partials.iter_mut())
                            .enumerate()
                            .for_each(run_chunk);
                    }
                    n_chunks
                })
            }
        }
    }

    /// Versão em lote de 4 tokens de [`Self::matvec_fused_chunks`]: calcula `outs[0..4] = W * xs[0..4]`
    /// por fatia de `chunk_rows` linhas e executa `on_chunk(row0, [c0, c1, c2, c3], partial_x4)`
    /// dentro da **mesma barreira Rayon**.
    ///
    /// Retorna quantas fatias de `partials` foram preenchidas (`0` se os 4 `xs` forem nulos).
    pub fn matmul4_fused_chunks<F>(
        &self,
        xs: [&[f32]; 4],
        q_inputs: [&mut [i8]; 4],
        outs: [&mut [f32]; 4],
        chunk_rows: usize,
        partials: &mut [[Box<[f32]>; 4]],
        on_chunk: F,
    ) -> usize
    where
        F: Fn(usize, [&[f32]; 4], &mut [Box<[f32]>; 4]) + Sync,
    {
        let in_dim = self.in_dim;
        let chunk_rows = chunk_rows.max(1);
        let n_chunks = self.out_dim.div_ceil(chunk_rows);
        debug_assert!(xs.iter().all(|x| x.len() == in_dim));
        debug_assert!(outs.iter().all(|o| o.len() == self.out_dim));
        debug_assert!(q_inputs.iter().all(|q| q.len() >= in_dim));
        debug_assert!(partials.len() >= n_chunks);

        let partials = &mut partials[..n_chunks];
        let [q0, q1, q2, q3] = q_inputs;
        let q0 = &mut q0[..in_dim];
        let q1 = &mut q1[..in_dim];
        let q2 = &mut q2[..in_dim];
        let q3 = &mut q3[..in_dim];
        let use_parallel = n_chunks > 1
            && self.out_dim.saturating_mul(in_dim).saturating_mul(4) >= PARALLEL_MATVEC_MIN_MACS;

        match &self.storage {
            QuantizedStorage::W8 { data, scales } => {
                let s0 = quantize_slice_symmetric(xs[0], q0);
                let s1 = quantize_slice_symmetric(xs[1], q1);
                let s2 = quantize_slice_symmetric(xs[2], q2);
                let s3 = quantize_slice_symmetric(xs[3], q3);

                if s0 == 0.0 && s1 == 0.0 && s2 == 0.0 && s3 == 0.0 {
                    return 0;
                }

                let qx0: &[i8] = q0;
                let qx1: &[i8] = q1;
                let qx2: &[i8] = q2;
                let qx3: &[i8] = q3;
                let [out0, out1, out2, out3] = outs;

                let run_chunk = |chunk_idx: usize,
                                 c0: &mut [f32],
                                 c1: &mut [f32],
                                 c2: &mut [f32],
                                 c3: &mut [f32],
                                 partial: &mut [Box<[f32]>; 4]| {
                    let row0 = chunk_idx * chunk_rows;
                    compute_w8_row_range_x4(
                        data,
                        scales,
                        in_dim,
                        row0,
                        [c0, c1, c2, c3],
                        [qx0, qx1, qx2, qx3],
                        [s0, s1, s2, s3],
                    );
                    on_chunk(row0, [c0, c1, c2, c3], partial);
                };

                if use_parallel {
                    (
                        out0.par_chunks_mut(chunk_rows),
                        out1.par_chunks_mut(chunk_rows),
                        out2.par_chunks_mut(chunk_rows),
                        out3.par_chunks_mut(chunk_rows),
                        partials.par_iter_mut(),
                    )
                        .into_par_iter()
                        .enumerate()
                        .for_each(|(idx, (c0, c1, c2, c3, partial))| {
                            run_chunk(idx, c0, c1, c2, c3, partial);
                        });
                } else {
                    for (idx, ((((c0, c1), c2), c3), partial)) in out0
                        .chunks_mut(chunk_rows)
                        .zip(out1.chunks_mut(chunk_rows))
                        .zip(out2.chunks_mut(chunk_rows))
                        .zip(out3.chunks_mut(chunk_rows))
                        .zip(partials.iter_mut())
                        .enumerate()
                    {
                        run_chunk(idx, c0, c1, c2, c3, partial);
                    }
                }
                n_chunks
            }
            QuantizedStorage::Q4 {
                blocks,
                blocks_per_row,
            } => {
                let n_blk = *blocks_per_row;
                let use_nta = self.weight_bytes() >= NTA_PREFETCH_MIN_BYTES;

                with_quantized_q8_blocks_x4(
                    xs,
                    [q0, q1, q2, q3],
                    n_blk,
                    |qx_refs, x_scales, x_bias, all_zero| {
                        if all_zero.iter().all(|&z| z) {
                            return 0;
                        }

                        let [out0, out1, out2, out3] = outs;
                        let run_chunk =
                            |chunk_idx: usize,
                             c0: &mut [f32],
                             c1: &mut [f32],
                             c2: &mut [f32],
                             c3: &mut [f32],
                             partial: &mut [Box<[f32]>; 4]| {
                                let row0 = chunk_idx * chunk_rows;
                                compute_q4_row_range_x4(
                                    blocks,
                                    n_blk,
                                    row0,
                                    [c0, c1, c2, c3],
                                    qx_refs,
                                    x_scales,
                                    x_bias,
                                    in_dim,
                                    use_nta,
                                );
                                on_chunk(row0, [c0, c1, c2, c3], partial);
                            };

                        if use_parallel {
                            (
                                out0.par_chunks_mut(chunk_rows),
                                out1.par_chunks_mut(chunk_rows),
                                out2.par_chunks_mut(chunk_rows),
                                out3.par_chunks_mut(chunk_rows),
                                partials.par_iter_mut(),
                            )
                                .into_par_iter()
                                .enumerate()
                                .for_each(
                                    |(idx, (c0, c1, c2, c3, partial))| {
                                        run_chunk(idx, c0, c1, c2, c3, partial);
                                    },
                                );
                        } else {
                            for (idx, ((((c0, c1), c2), c3), partial)) in out0
                                .chunks_mut(chunk_rows)
                                .zip(out1.chunks_mut(chunk_rows))
                                .zip(out2.chunks_mut(chunk_rows))
                                .zip(out3.chunks_mut(chunk_rows))
                                .zip(partials.iter_mut())
                                .enumerate()
                            {
                                run_chunk(idx, c0, c1, c2, c3, partial);
                            }
                        }
                        n_chunks
                    },
                )
            }
        }
    }

    /// Avalia o produto escalar apenas sobre os índices de linha em `rows`
    /// e retorna o `TokenId` de maior score com desempate determinístico.
    pub fn argmax_rows(
        &self,
        x: &[f32],
        rows: &[usize],
        q_input_scratch: &mut [i8],
    ) -> Option<TokenId> {
        debug_assert_eq!(x.len(), self.in_dim);
        debug_assert!(q_input_scratch.len() >= self.in_dim);

        if rows.is_empty() {
            return None;
        }

        let best = match &self.storage {
            QuantizedStorage::W8 { data, scales } => {
                let qx = &mut q_input_scratch[..self.in_dim];
                let scale_x = quantize_slice_symmetric(x, qx);
                if scale_x == 0.0 {
                    return TokenId::try_from(rows[0]).ok();
                }

                let qx_ref: &[i8] = qx;
                let in_dim = self.in_dim;

                if rows.len() >= PARALLEL_SPARSE_THRESHOLD {
                    rows.par_iter()
                        .filter(|&&row| row < self.out_dim)
                        .map(|&row| {
                            let start = row * in_dim;
                            let acc = dot_i8(&data[start..start + in_dim], qx_ref);
                            let score = (acc as f32) * (scales[row] * scale_x);
                            (row, score)
                        })
                        .reduce_with(pick_better)
                } else {
                    let mut best_pair: Option<(usize, f32)> = None;
                    for &row in rows {
                        if row >= self.out_dim {
                            continue;
                        }
                        let start = row * in_dim;
                        let acc = dot_i8(&data[start..start + in_dim], qx_ref);
                        let score = (acc as f32) * (scales[row] * scale_x);
                        best_pair = Some(match best_pair {
                            Some(curr) => pick_better(curr, (row, score)),
                            None => (row, score),
                        });
                    }
                    best_pair
                }
            }
            QuantizedStorage::Q4 {
                blocks,
                blocks_per_row,
            } => {
                let qx = &mut q_input_scratch[..self.in_dim];
                let n_blk = *blocks_per_row;
                let in_dim = self.in_dim;
                let out_dim = self.out_dim;

                with_quantized_q8_blocks(x, qx, n_blk, |qx_ref, x_scales, x_bias, all_zero| {
                    if all_zero {
                        return Some((rows[0], 0.0_f32));
                    }
                    if rows.len() >= PARALLEL_SPARSE_THRESHOLD {
                        rows.par_iter()
                            .filter(|&&row| row < out_dim)
                            .map(|&row| {
                                let row_blocks = &blocks[row * n_blk..(row + 1) * n_blk];
                                let score =
                                    dot_q4_row(row_blocks, qx_ref, x_scales, x_bias, in_dim);
                                (row, score)
                            })
                            .reduce_with(pick_better)
                    } else {
                        let mut best_pair: Option<(usize, f32)> = None;
                        for &row in rows {
                            if row >= out_dim {
                                continue;
                            }
                            let row_blocks = &blocks[row * n_blk..(row + 1) * n_blk];
                            let score = dot_q4_row(row_blocks, qx_ref, x_scales, x_bias, in_dim);
                            best_pair = Some(match best_pair {
                                Some(curr) => pick_better(curr, (row, score)),
                                None => (row, score),
                            });
                        }
                        best_pair
                    }
                })
            }
        };

        best.and_then(|(row, _)| TokenId::try_from(row).ok())
    }

    /// Calcula os logits **apenas** para as linhas em `rows`, gravando o resultado
    /// em `out_scores` (zero realocação após o warm-up).
    pub fn scores_for_rows(
        &self,
        x: &[f32],
        rows: &[usize],
        q_input_scratch: &mut [i8],
        out_scores: &mut Vec<f32>,
    ) {
        debug_assert_eq!(x.len(), self.in_dim);
        debug_assert!(q_input_scratch.len() >= self.in_dim);

        out_scores.clear();
        if rows.is_empty() {
            return;
        }

        match &self.storage {
            QuantizedStorage::W8 { data, scales } => {
                let qx = &mut q_input_scratch[..self.in_dim];
                let scale_x = quantize_slice_symmetric(x, qx);
                if scale_x == 0.0 {
                    out_scores.resize(rows.len(), 0.0);
                    return;
                }

                let qx_ref: &[i8] = qx;
                let in_dim = self.in_dim;

                if rows.len() >= PARALLEL_SPARSE_THRESHOLD {
                    out_scores.resize(rows.len(), 0.0);
                    out_scores
                        .par_iter_mut()
                        .zip(rows.par_iter())
                        .for_each(|(dst, &row)| {
                            if row < self.out_dim {
                                let start = row * in_dim;
                                let acc = dot_i8(&data[start..start + in_dim], qx_ref);
                                *dst = (acc as f32) * (scales[row] * scale_x);
                            } else {
                                *dst = f32::NEG_INFINITY;
                            }
                        });
                } else {
                    out_scores.reserve(rows.len());
                    for &row in rows {
                        if row < self.out_dim {
                            let start = row * in_dim;
                            let acc = dot_i8(&data[start..start + in_dim], qx_ref);
                            out_scores.push((acc as f32) * (scales[row] * scale_x));
                        } else {
                            out_scores.push(f32::NEG_INFINITY);
                        }
                    }
                }
            }
            QuantizedStorage::Q4 {
                blocks,
                blocks_per_row,
            } => {
                let qx = &mut q_input_scratch[..self.in_dim];
                let n_blk = *blocks_per_row;
                let in_dim = self.in_dim;
                let out_dim = self.out_dim;

                with_quantized_q8_blocks(x, qx, n_blk, |qx_ref, x_scales, x_bias, all_zero| {
                    if all_zero {
                        out_scores.resize(rows.len(), 0.0);
                        return;
                    }
                    if rows.len() >= PARALLEL_SPARSE_THRESHOLD {
                        out_scores.resize(rows.len(), 0.0);
                        out_scores
                            .par_iter_mut()
                            .zip(rows.par_iter())
                            .for_each(|(dst, &row)| {
                                if row < out_dim {
                                    let row_blocks = &blocks[row * n_blk..(row + 1) * n_blk];
                                    *dst = dot_q4_row(row_blocks, qx_ref, x_scales, x_bias, in_dim);
                                } else {
                                    *dst = f32::NEG_INFINITY;
                                }
                            });
                    } else {
                        out_scores.reserve(rows.len());
                        for &row in rows {
                            if row < out_dim {
                                let row_blocks = &blocks[row * n_blk..(row + 1) * n_blk];
                                out_scores
                                    .push(dot_q4_row(row_blocks, qx_ref, x_scales, x_bias, in_dim));
                            } else {
                                out_scores.push(f32::NEG_INFINITY);
                            }
                        }
                    }
                });
            }
        }
    }

    /// Pré-quantiza `x` em `prep` conforme o formato interno da matriz (`W8` ou `Q4`).
    pub fn prepare_input(&self, x: &[f32], prep: &mut PreparedInput) {
        let in_dim = self.in_dim;

        assert_eq!(x.len(), in_dim, "prepare_input: input dimension mismatch");
        assert!(
            prep.q_data.len() >= in_dim,
            "prepare_input: q_data too small"
        );

        match &self.storage {
            QuantizedStorage::W8 { .. } => {
                let scale = quantize_slice_symmetric(x, &mut prep.q_data[..in_dim]);
                prep.w8_scale = scale;
                prep.all_zero = scale == 0.0;
            }
            QuantizedStorage::Q4 { blocks_per_row, .. } => {
                let n_blk = *blocks_per_row;

                assert!(prep.q4_scales.len() >= n_blk);
                assert!(prep.q4_bias.len() >= n_blk);

                prep.all_zero = quantize_q8_blocks_into(
                    x,
                    &mut prep.q_data[..in_dim],
                    &mut prep.q4_scales[..n_blk],
                    &mut prep.q4_bias[..n_blk],
                );
            }
        }

        // Só marca como válida depois que a preparação terminou.
        prep.prepared_format = Some(self.format());
        prep.prepared_in_dim = in_dim;
    }

    /// Calcula `out = W * x` na thread atual (sem disparar Rayon interno).
    /// Ideal para matrizes pequenas (LoRAs) já executando dentro de um `rayon::scope`.
    pub fn matvec_serial_into(&self, x: &[f32], q_input_scratch: &mut [i8], out: &mut [f32]) {
        let in_dim = self.in_dim;
        debug_assert_eq!(x.len(), in_dim);
        debug_assert_eq!(out.len(), self.out_dim);
        debug_assert!(q_input_scratch.len() >= in_dim);

        match &self.storage {
            QuantizedStorage::W8 { data, scales } => {
                let qx = &mut q_input_scratch[..in_dim];
                let scale_x = quantize_slice_symmetric(x, qx);
                if scale_x == 0.0 {
                    out.fill(0.0);
                    return;
                }
                compute_w8_row_range(data, scales, in_dim, 0, out, qx, scale_x);
            }
            QuantizedStorage::Q4 {
                blocks,
                blocks_per_row,
            } => {
                let qx = &mut q_input_scratch[..in_dim];
                let n_blk = *blocks_per_row;
                let use_nta = self.weight_bytes() >= NTA_PREFETCH_MIN_BYTES;

                with_quantized_q8_blocks(x, qx, n_blk, |qx_ref, x_scales, x_bias, all_zero| {
                    if all_zero {
                        out.fill(0.0);
                        return;
                    }
                    compute_q4_row_range(
                        blocks, n_blk, 0, out, qx_ref, x_scales, x_bias, in_dim, use_nta,
                    );
                });
            }
        }
    }

    /// Versão em lote de 4 tokens de [`Self::matvec_serial_into`] (sem disparar Rayon interno).
    pub fn matmul4_serial_into(
        &self,
        xs: [&[f32]; 4],
        q_inputs: [&mut [i8]; 4],
        outs: [&mut [f32]; 4],
    ) {
        let in_dim = self.in_dim;
        debug_assert!(xs.iter().all(|x| x.len() == in_dim));
        debug_assert!(outs.iter().all(|o| o.len() == self.out_dim));
        debug_assert!(q_inputs.iter().all(|q| q.len() >= in_dim));

        let [q0, q1, q2, q3] = q_inputs;
        let q0 = &mut q0[..in_dim];
        let q1 = &mut q1[..in_dim];
        let q2 = &mut q2[..in_dim];
        let q3 = &mut q3[..in_dim];

        match &self.storage {
            QuantizedStorage::W8 { data, scales } => {
                let s0 = quantize_slice_symmetric(xs[0], q0);
                let s1 = quantize_slice_symmetric(xs[1], q1);
                let s2 = quantize_slice_symmetric(xs[2], q2);
                let s3 = quantize_slice_symmetric(xs[3], q3);

                if s0 == 0.0 && s1 == 0.0 && s2 == 0.0 && s3 == 0.0 {
                    for out in outs {
                        out.fill(0.0);
                    }
                    return;
                }

                let qx0: &[i8] = q0;
                let qx1: &[i8] = q1;
                let qx2: &[i8] = q2;
                let qx3: &[i8] = q3;
                let [out0, out1, out2, out3] = outs;

                compute_w8_row_range_x4(
                    data,
                    scales,
                    in_dim,
                    0,
                    [out0, out1, out2, out3],
                    [qx0, qx1, qx2, qx3],
                    [s0, s1, s2, s3],
                );
            }
            QuantizedStorage::Q4 {
                blocks,
                blocks_per_row,
            } => {
                let n_blk = *blocks_per_row;
                let use_nta = self.weight_bytes() >= NTA_PREFETCH_MIN_BYTES;

                with_quantized_q8_blocks_x4(
                    xs,
                    [q0, q1, q2, q3],
                    n_blk,
                    |qx_refs, x_scales, x_bias, all_zero| {
                        if all_zero.iter().all(|&z| z) {
                            for out in outs {
                                out.fill(0.0);
                            }
                            return;
                        }
                        let [out0, out1, out2, out3] = outs;
                        compute_q4_row_range_x4(
                            blocks,
                            n_blk,
                            0,
                            [out0, out1, out2, out3],
                            qx_refs,
                            x_scales,
                            x_bias,
                            in_dim,
                            use_nta,
                        );
                    },
                );
            }
        }
    }

    /// Agenda o cálculo de `out = W * prep` em fatias de `chunk_rows` dentro de um `rayon::scope`
    /// já aberto (elimina barreiras redundantes entre matrizes independentes).
    pub fn spawn_matvec_in_scope<'s>(
        &'s self,
        scope: &rayon::Scope<'s>,
        prep: &'s PreparedInput,
        out: &'s mut [f32],
        chunk_rows: usize,
    ) {
        let in_dim = self.in_dim;
        let chunk_rows = chunk_rows.max(1);
        assert_eq!(out.len(), self.out_dim);

        prep.validate_for(self.format(), self.in_dim);

        if prep.all_zero {
            out.fill(0.0);
            return;
        }

        match &self.storage {
            QuantizedStorage::W8 { data, scales } => {
                let qx: &[i8] = &prep.q_data[..in_dim];
                let scale_x = prep.w8_scale;
                for (chunk_idx, chunk) in out.chunks_mut(chunk_rows).enumerate() {
                    let row0 = chunk_idx * chunk_rows;
                    scope.spawn(move |_| {
                        compute_w8_row_range(data, scales, in_dim, row0, chunk, qx, scale_x);
                    });
                }
            }
            QuantizedStorage::Q4 {
                blocks,
                blocks_per_row,
            } => {
                let n_blk = *blocks_per_row;
                let use_nta = self.weight_bytes() >= NTA_PREFETCH_MIN_BYTES;
                let qx: &[i8] = &prep.q_data[..in_dim];
                let x_scales: &[f32] = &prep.q4_scales[..n_blk];
                let x_bias: &[f32] = &prep.q4_bias[..n_blk];

                for (chunk_idx, chunk) in out.chunks_mut(chunk_rows).enumerate() {
                    let row0 = chunk_idx * chunk_rows;
                    scope.spawn(move |_| {
                        compute_q4_row_range(
                            blocks, n_blk, row0, chunk, qx, x_scales, x_bias, in_dim, use_nta,
                        );
                    });
                }
            }
        }
    }

    /// Versão em lote de 4 tokens de [`Self::spawn_matvec_in_scope`].
    pub fn spawn_matmul4_in_scope<'s>(
        &'s self,
        scope: &rayon::Scope<'s>,
        preps: [&'s PreparedInput; 4],
        outs: [&'s mut [f32]; 4],
        chunk_rows: usize,
    ) {
        let in_dim = self.in_dim;
        let chunk_rows = chunk_rows.max(1);
        assert!(outs.iter().all(|o| o.len() == self.out_dim));

        if preps.iter().all(|p| p.all_zero) {
            for out in outs {
                out.fill(0.0);
            }
            return;
        }

        let [out0, out1, out2, out3] = outs;

        match &self.storage {
            QuantizedStorage::W8 { data, scales } => {
                let qx0: &[i8] = &preps[0].q_data[..in_dim];
                let qx1: &[i8] = &preps[1].q_data[..in_dim];
                let qx2: &[i8] = &preps[2].q_data[..in_dim];
                let qx3: &[i8] = &preps[3].q_data[..in_dim];
                let s0 = preps[0].w8_scale;
                let s1 = preps[1].w8_scale;
                let s2 = preps[2].w8_scale;
                let s3 = preps[3].w8_scale;

                for (chunk_idx, (((c0, c1), c2), c3)) in out0
                    .chunks_mut(chunk_rows)
                    .zip(out1.chunks_mut(chunk_rows))
                    .zip(out2.chunks_mut(chunk_rows))
                    .zip(out3.chunks_mut(chunk_rows))
                    .enumerate()
                {
                    let row0 = chunk_idx * chunk_rows;
                    scope.spawn(move |_| {
                        compute_w8_row_range_x4(
                            data,
                            scales,
                            in_dim,
                            row0,
                            [c0, c1, c2, c3],
                            [qx0, qx1, qx2, qx3],
                            [s0, s1, s2, s3],
                        );
                    });
                }
            }
            QuantizedStorage::Q4 {
                blocks,
                blocks_per_row,
            } => {
                let n_blk = *blocks_per_row;
                let use_nta = self.weight_bytes() >= NTA_PREFETCH_MIN_BYTES;
                let qx_refs: [&[i8]; 4] = [
                    &preps[0].q_data[..in_dim],
                    &preps[1].q_data[..in_dim],
                    &preps[2].q_data[..in_dim],
                    &preps[3].q_data[..in_dim],
                ];
                let x_scales: [&[f32]; 4] = [
                    &preps[0].q4_scales[..n_blk],
                    &preps[1].q4_scales[..n_blk],
                    &preps[2].q4_scales[..n_blk],
                    &preps[3].q4_scales[..n_blk],
                ];
                let x_bias: [&[f32]; 4] = [
                    &preps[0].q4_bias[..n_blk],
                    &preps[1].q4_bias[..n_blk],
                    &preps[2].q4_bias[..n_blk],
                    &preps[3].q4_bias[..n_blk],
                ];

                for (chunk_idx, (((c0, c1), c2), c3)) in out0
                    .chunks_mut(chunk_rows)
                    .zip(out1.chunks_mut(chunk_rows))
                    .zip(out2.chunks_mut(chunk_rows))
                    .zip(out3.chunks_mut(chunk_rows))
                    .enumerate()
                {
                    let row0 = chunk_idx * chunk_rows;
                    scope.spawn(move |_| {
                        compute_q4_row_range_x4(
                            blocks,
                            n_blk,
                            row0,
                            [c0, c1, c2, c3],
                            qx_refs,
                            x_scales,
                            x_bias,
                            in_dim,
                            use_nta,
                        );
                    });
                }
            }
        }
    }

    /// Calcula apenas as `out_prefix.len()` primeiras linhas (`0..n_rows`) da matriz,
    /// mantendo o mesmo caminho paralelo com `PREFETCHNTA` e zero indireção.
    pub fn matvec_prefix_into(
        &self,
        x: &[f32],
        q_input_scratch: &mut [i8],
        out_prefix: &mut [f32],
    ) {
        let n_rows = out_prefix.len();
        debug_assert_eq!(x.len(), self.in_dim);
        debug_assert!(n_rows <= self.out_dim);
        debug_assert!(q_input_scratch.len() >= self.in_dim);

        if n_rows == 0 {
            return;
        }

        match &self.storage {
            QuantizedStorage::W8 { data, scales } => {
                let qx = &mut q_input_scratch[..self.in_dim];
                let scale_x = quantize_slice_symmetric(x, qx);
                if scale_x == 0.0 {
                    out_prefix.fill(0.0);
                    return;
                }
                let qx_ref: &[i8] = qx;
                let in_dim = self.in_dim;
                if n_rows.saturating_mul(in_dim) >= PARALLEL_MATVEC_MIN_MACS {
                    out_prefix
                        .par_chunks_mut(PARALLEL_ROW_CHUNK)
                        .enumerate()
                        .for_each(|(chunk_idx, chunk)| {
                            let row0 = chunk_idx * PARALLEL_ROW_CHUNK;
                            for (i, dst) in chunk.iter_mut().enumerate() {
                                let row = row0 + i;
                                let start = row * in_dim;
                                let acc = dot_i8(&data[start..start + in_dim], qx_ref);
                                *dst = (acc as f32) * (scales[row] * scale_x);
                            }
                        });
                } else {
                    for (row, dst) in out_prefix.iter_mut().enumerate() {
                        let start = row * in_dim;
                        let acc = dot_i8(&data[start..start + in_dim], qx_ref);
                        *dst = (acc as f32) * (scales[row] * scale_x);
                    }
                }
            }
            QuantizedStorage::Q4 {
                blocks,
                blocks_per_row,
            } => {
                let qx = &mut q_input_scratch[..self.in_dim];
                let n_blk = *blocks_per_row;
                let in_dim = self.in_dim;
                let prefix_bytes = n_rows * n_blk * std::mem::size_of::<Q4Block>();
                let use_nta = prefix_bytes >= NTA_PREFETCH_MIN_BYTES;

                with_quantized_q8_blocks(x, qx, n_blk, |qx_ref, x_scales, x_bias, all_zero| {
                    if all_zero {
                        out_prefix.fill(0.0);
                        return;
                    }
                    if n_rows.saturating_mul(in_dim) >= PARALLEL_MATVEC_MIN_MACS {
                        out_prefix
                            .par_chunks_mut(PARALLEL_ROW_CHUNK)
                            .enumerate()
                            .for_each(|(chunk_idx, chunk)| {
                                let row0 = chunk_idx * PARALLEL_ROW_CHUNK;
                                compute_q4_row_range(
                                    blocks, n_blk, row0, chunk, qx_ref, x_scales, x_bias, in_dim,
                                    use_nta,
                                );
                            });
                    } else {
                        compute_q4_row_range(
                            blocks, n_blk, 0, out_prefix, qx_ref, x_scales, x_bias, in_dim, use_nta,
                        );
                    }
                });
            }
        }
    }
}

fn pack_row_q4(row: &[f32], out_blocks: &mut Vec<Q4Block>) {
    let half = Q4_BLOCK_SIZE / 2;
    for chunk in row.chunks(Q4_BLOCK_SIZE) {
        let mut max_abs = 0.0_f32;
        for &v in chunk {
            let abs = v.abs();
            if abs > max_abs {
                max_abs = abs;
            }
        }

        if max_abs == 0.0 || !max_abs.is_finite() {
            out_blocks.push(Q4Block {
                scale_f16: 0,
                qs: [0x88; Q4_BLOCK_SIZE / 2],
            });
            continue;
        }

        let scale = max_abs / 7.0;
        let scale_f16 = f32_to_f16(scale);
        let eff_scale = f16_to_f32(scale_f16);
        let inv_scale = if eff_scale > 0.0 {
            1.0 / eff_scale
        } else {
            0.0
        };

        let mut qs = [0x88_u8; Q4_BLOCK_SIZE / 2];
        for (j, byte_slot) in qs.iter_mut().enumerate() {
            let lo = chunk
                .get(j)
                .map_or(8_u8, |&v| quantize_nibble(v, inv_scale));
            let hi = chunk
                .get(j + half)
                .map_or(8_u8, |&v| quantize_nibble(v, inv_scale));
            *byte_slot = lo | (hi << 4);
        }

        out_blocks.push(Q4Block { scale_f16, qs });
    }
}

#[inline]
fn quantize_nibble(val: f32, inv_scale: f32) -> u8 {
    let scaled = (val * inv_scale).round();
    if !scaled.is_finite() {
        return 8;
    }
    let clamped = scaled.clamp(-8.0, 7.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let u = (clamped + 8.0) as u8;
    u
}

fn with_quantized_q8_blocks<R, F>(x: &[f32], qx: &mut [i8], n_blocks: usize, f: F) -> R
where
    F: FnOnce(&[i8], &[f32], &[f32], bool) -> R,
{
    if n_blocks <= MAX_STACK_Q4_BLOCKS {
        let mut x_scales = [0.0_f32; MAX_STACK_Q4_BLOCKS];
        let mut x_bias = [0.0_f32; MAX_STACK_Q4_BLOCKS];
        let all_zero =
            quantize_q8_blocks_into(x, qx, &mut x_scales[..n_blocks], &mut x_bias[..n_blocks]);
        f(qx, &x_scales[..n_blocks], &x_bias[..n_blocks], all_zero)
    } else {
        let mut x_scales = vec![0.0_f32; n_blocks];
        let mut x_bias = vec![0.0_f32; n_blocks];
        let all_zero = quantize_q8_blocks_into(x, qx, &mut x_scales, &mut x_bias);
        f(qx, &x_scales, &x_bias, all_zero)
    }
}

fn with_quantized_q8_blocks_x4<R, F>(
    xs: [&[f32]; 4],
    qxs: [&mut [i8]; 4],
    n_blocks: usize,
    f: F,
) -> R
where
    F: FnOnce([&[i8]; 4], [&[f32]; 4], [&[f32]; 4], [bool; 4]) -> R,
{
    let [q0, q1, q2, q3] = qxs;
    if n_blocks <= MAX_STACK_Q4_BLOCKS {
        let mut s0 = [0.0_f32; MAX_STACK_Q4_BLOCKS];
        let mut s1 = [0.0_f32; MAX_STACK_Q4_BLOCKS];
        let mut s2 = [0.0_f32; MAX_STACK_Q4_BLOCKS];
        let mut s3 = [0.0_f32; MAX_STACK_Q4_BLOCKS];
        let mut b0 = [0.0_f32; MAX_STACK_Q4_BLOCKS];
        let mut b1 = [0.0_f32; MAX_STACK_Q4_BLOCKS];
        let mut b2 = [0.0_f32; MAX_STACK_Q4_BLOCKS];
        let mut b3 = [0.0_f32; MAX_STACK_Q4_BLOCKS];

        let z0 = quantize_q8_blocks_into(xs[0], q0, &mut s0[..n_blocks], &mut b0[..n_blocks]);
        let z1 = quantize_q8_blocks_into(xs[1], q1, &mut s1[..n_blocks], &mut b1[..n_blocks]);
        let z2 = quantize_q8_blocks_into(xs[2], q2, &mut s2[..n_blocks], &mut b2[..n_blocks]);
        let z3 = quantize_q8_blocks_into(xs[3], q3, &mut s3[..n_blocks], &mut b3[..n_blocks]);

        f(
            [q0, q1, q2, q3],
            [
                &s0[..n_blocks],
                &s1[..n_blocks],
                &s2[..n_blocks],
                &s3[..n_blocks],
            ],
            [
                &b0[..n_blocks],
                &b1[..n_blocks],
                &b2[..n_blocks],
                &b3[..n_blocks],
            ],
            [z0, z1, z2, z3],
        )
    } else {
        let mut s0 = vec![0.0_f32; n_blocks];
        let mut s1 = vec![0.0_f32; n_blocks];
        let mut s2 = vec![0.0_f32; n_blocks];
        let mut s3 = vec![0.0_f32; n_blocks];
        let mut b0 = vec![0.0_f32; n_blocks];
        let mut b1 = vec![0.0_f32; n_blocks];
        let mut b2 = vec![0.0_f32; n_blocks];
        let mut b3 = vec![0.0_f32; n_blocks];

        let z0 = quantize_q8_blocks_into(xs[0], q0, &mut s0, &mut b0);
        let z1 = quantize_q8_blocks_into(xs[1], q1, &mut s1, &mut b1);
        let z2 = quantize_q8_blocks_into(xs[2], q2, &mut s2, &mut b2);
        let z3 = quantize_q8_blocks_into(xs[3], q3, &mut s3, &mut b3);

        f(
            [q0, q1, q2, q3],
            [&s0, &s1, &s2, &s3],
            [&b0, &b1, &b2, &b3],
            [z0, z1, z2, z3],
        )
    }
}

fn quantize_q8_blocks_into(
    x: &[f32],
    qx: &mut [i8],
    x_scales: &mut [f32],
    x_bias: &mut [f32],
) -> bool {
    let mut all_zero = true;
    for (b, (src, dst)) in x
        .chunks(Q4_BLOCK_SIZE)
        .zip(qx.chunks_mut(Q4_BLOCK_SIZE))
        .enumerate()
    {
        let mut max_abs = 0.0_f32;
        for &v in src {
            let abs = v.abs();
            if abs > max_abs {
                max_abs = abs;
            }
        }
        if max_abs == 0.0 || !max_abs.is_finite() {
            dst.fill(0);
            x_scales[b] = 0.0;
            x_bias[b] = 0.0;
            continue;
        }
        all_zero = false;
        let scale = max_abs / 127.0;
        let inv_scale = 127.0 / max_abs;
        let mut q_sum = 0_i32;
        for (out_q, &val) in dst.iter_mut().zip(src.iter()) {
            let q = quantize_scalar(val, inv_scale);
            *out_q = q;
            q_sum += i32::from(q);
        }
        x_scales[b] = scale;
        x_bias[b] = -8.0 * scale * (q_sum as f32);
    }
    all_zero
}

#[inline]
fn pick_better(a: (usize, f32), b: (usize, f32)) -> (usize, f32) {
    if a.1 > b.1 || (a.1 == b.1 && a.0 <= b.0) {
        a
    } else {
        b
    }
}

/// Quantiza um vetor `f32` em `i8` simétrico `[-127, 127]` retornando a escala `max(|x|) / 127.0`.
#[inline]
pub fn quantize_slice_symmetric(src: &[f32], dst: &mut [i8]) -> f32 {
    let mut max_abs = 0.0_f32;
    for &v in src {
        let abs = v.abs();
        if abs > max_abs {
            max_abs = abs;
        }
    }

    if max_abs == 0.0 || !max_abs.is_finite() {
        dst.fill(0);
        return 0.0;
    }

    let scale = max_abs / 127.0;
    let inv_scale = 127.0 / max_abs;
    for (out, &val) in dst.iter_mut().zip(src.iter()) {
        *out = quantize_scalar(val, inv_scale);
    }
    scale
}

#[inline]
fn quantize_scalar(val: f32, inv_scale: f32) -> i8 {
    let scaled = (val * inv_scale).round();
    if !scaled.is_finite() {
        return 0;
    }
    let clamped = scaled.clamp(-127.0, 127.0);
    #[allow(clippy::cast_possible_truncation)]
    let q = clamped as i8;
    q
}

#[cfg(test)]
mod tests {
    use ns_kernels::{dot_q3_row, dot_q3_row_scalar, dot_q4_row_scalar, quantize_row_q3};

    use super::*;

    #[cfg(test)]
    fn weights(out: usize, inn: usize) -> Vec<f32> {
        (0..out * inn)
            .map(|i| (((i * 2654435761usize) >> 7) % 255) as f32 / 127.0 - 1.0)
            .collect()
    }

    #[cfg(test)]
    fn input(n: usize, seed: usize) -> Vec<f32> {
        (0..n)
            .map(|i| (((i + seed) * 40503) % 200) as f32 / 100.0 - 1.0)
            .collect()
    }

    #[cfg(test)]
    fn mats(out: usize, inn: usize) -> Vec<(QuantFormat, QuantizedMatrix)> {
        let w = weights(out, inn);
        [QuantFormat::W8, QuantFormat::Q4]
            .into_iter()
            .map(|f| {
                (
                    f,
                    QuantizedMatrix::from_f32_with_format(&w, out, inn, f)
                        .expect("quantize test matrix"),
                )
            })
            .collect()
    }

    #[cfg(test)]
    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    /// Quantiza `x` em blocos de 32 (Q8) como o runtime: devolve (qx, x_scales, x_bias4).
    #[cfg(test)]
    fn quant_x(x: &[f32]) -> (Vec<i8>, Vec<f32>, Vec<f32>) {
        let mut qx = vec![0_i8; x.len()];
        let mut scales = Vec::new();
        let mut bias4 = Vec::new();
        for (xc, qc) in x.chunks(32).zip(qx.chunks_mut(32)) {
            let max_abs = xc.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
            let scale = if max_abs == 0.0 { 0.0 } else { max_abs / 127.0 };
            let inv = if scale == 0.0 { 0.0 } else { 1.0 / scale };
            let mut sum = 0_i32;
            for (q, &v) in qc.iter_mut().zip(xc) {
                *q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                sum += i32::from(*q);
            }
            scales.push(scale);
            bias4.push(4.0 * scale * sum as f32);
        }
        (qx, scales, bias4)
    }

    #[cfg(test)]
    fn dequant_row(blocks: &[Q3Block], n: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(blocks.len() * 64);
        for b in blocks {
            let s = f16_to_f32(b.scale_f16);
            for i in 0..64 {
                let low = (b.qs_low[i % 16] >> (2 * (i / 16))) & 3;
                let hi = (b.qs_hi[i / 8] >> (i % 8)) & 1;
                let code = i32::from(low | (hi << 2));
                out.push((code - 4) as f32 * s);
            }
        }
        out.truncate(n);
        out
    }

    #[test]
    fn quantized_matvec_matches_f32_within_small_tolerance()
    -> Result<(), Box<dyn std::error::Error>> {
        let out_dim = 16;
        let in_dim = 64;
        let mut w = Vec::with_capacity(out_dim * in_dim);
        for r in 0..out_dim {
            for c in 0..in_dim {
                let angle = ((r * 13 + c * 7) as f32) * 0.17;
                w.push(angle.sin() * 1.5);
            }
        }
        let x: Vec<f32> = (0..in_dim).map(|i| ((i as f32) * 0.23).cos()).collect();

        let qmat = QuantizedMatrix::from_f32(&w, out_dim, in_dim)?;
        let mut q_scratch = vec![0_i8; in_dim];
        let mut got = vec![0.0_f32; out_dim];
        qmat.matvec_into(&x, &mut q_scratch, &mut got);

        for row in 0..out_dim {
            let expected: f32 = w[row * in_dim..(row + 1) * in_dim]
                .iter()
                .zip(x.iter())
                .map(|(a, b)| a * b)
                .sum();
            let diff = (got[row] - expected).abs();
            assert!(
                diff < 0.15,
                "row {row}: expected {expected:.4}, got {:.4}",
                got[row]
            );
        }

        assert_eq!(qmat.weight_bytes(), out_dim * (in_dim + 4));
        Ok(())
    }

    #[test]
    fn parallel_matvec_is_bit_exact_with_sequential_reference()
    -> Result<(), Box<dyn std::error::Error>> {
        let out_dim = 768;
        let in_dim = 768;
        assert!(out_dim * in_dim >= PARALLEL_MATVEC_MIN_MACS);

        let mut w = Vec::with_capacity(out_dim * in_dim);
        for r in 0..out_dim {
            for c in 0..in_dim {
                w.push((((r * 31 + c * 17) % 251) as f32 - 125.0) * 0.01);
            }
        }
        let x: Vec<f32> = (0..in_dim).map(|i| ((i as f32) * 0.37).sin()).collect();

        let qmat = QuantizedMatrix::from_f32(&w, out_dim, in_dim)?;
        let mut q_scratch = vec![0_i8; in_dim];
        let mut got = vec![0.0_f32; out_dim];
        qmat.matvec_into(&x, &mut q_scratch, &mut got);

        let QuantizedStorage::W8 { data, scales } = &qmat.storage else {
            return Err("expected W8 storage".into());
        };

        let mut qx = vec![0_i8; in_dim];
        let scale_x = quantize_slice_symmetric(&x, &mut qx);
        for row in 0..out_dim {
            let start = row * in_dim;
            let acc = dot_i8(&data[start..start + in_dim], &qx);
            let expected = (acc as f32) * (scales[row] * scale_x);
            assert_eq!(got[row].to_bits(), expected.to_bits(), "row {row}");
        }
        Ok(())
    }

    #[test]
    fn dot_i8_matches_i64_reference_for_all_tail_lengths_and_extremes() {
        for len in 0..=200_usize {
            let a: Vec<i8> = (0..len)
                .map(|i| (((i * 37 + 11) % 255) as i32 - 127) as i8)
                .collect();
            let b: Vec<i8> = (0..len)
                .map(|i| (((i * 91 + 5) % 255) as i32 - 127) as i8)
                .collect();
            let want: i64 = a
                .iter()
                .zip(&b)
                .map(|(&x, &y)| i64::from(x) * i64::from(y))
                .sum();
            assert_eq!(i64::from(dot_i8(&a, &b)), want, "len {len}");
        }

        let worst = vec![-127_i8; MAX_QUANT_IN_DIM];
        assert_eq!(
            i64::from(dot_i8(&worst, &worst)),
            127 * 127 * MAX_QUANT_IN_DIM as i64
        );
    }

    #[test]
    fn q4_matvec_matches_f32_and_shrinks_ram_by_nearly_half()
    -> Result<(), Box<dyn std::error::Error>> {
        let out_dim = 64;
        let in_dim = 768;
        let mut w = Vec::with_capacity(out_dim * in_dim);
        for r in 0..out_dim {
            for c in 0..in_dim {
                w.push((((r * 19 + c * 7) % 61) as f32 - 30.0) * 0.015);
            }
        }
        let x: Vec<f32> = (0..in_dim).map(|i| ((i as f32) * 0.17).sin()).collect();

        let w8 = QuantizedMatrix::from_f32(&w, out_dim, in_dim)?;
        let q4 = QuantizedMatrix::from_f32_q4(&w, out_dim, in_dim)?;

        assert_eq!(q4.format(), QuantFormat::Q4);
        assert_eq!(q4.weight_bytes(), out_dim * (in_dim / Q4_BLOCK_SIZE) * 18);
        assert!(q4.weight_bytes() * 100 < w8.weight_bytes() * 57);

        let mut q_scratch = vec![0_i8; in_dim];
        let mut got_q4 = vec![0.0_f32; out_dim];
        q4.matvec_into(&x, &mut q_scratch, &mut got_q4);

        let mut exact = vec![0.0_f32; out_dim];
        for row in 0..out_dim {
            exact[row] = w[row * in_dim..(row + 1) * in_dim]
                .iter()
                .zip(x.iter())
                .map(|(a, b)| a * b)
                .sum();
        }
        let dot: f32 = exact.iter().zip(&got_q4).map(|(a, b)| a * b).sum();
        let norm_e: f32 = exact.iter().map(|v| v * v).sum::<f32>().sqrt();
        let norm_q: f32 = got_q4.iter().map(|v| v * v).sum::<f32>().sqrt();
        let cos_sim = dot / (norm_e * norm_q);
        assert!(cos_sim > 0.995, "expected cosine > 0.995, got {cos_sim:.6}");
        Ok(())
    }

    #[test]
    fn q4_simd_matches_scalar_for_aligned_and_unaligned_tail_dimensions()
    -> Result<(), Box<dyn std::error::Error>> {
        for in_dim in [1_usize, 7, 15, 16, 31, 32, 33, 63, 64, 100, 768] {
            let out_dim = 8;
            let mut w = Vec::with_capacity(out_dim * in_dim);
            for r in 0..out_dim {
                for c in 0..in_dim {
                    w.push((((r * 23 + c * 13) % 41) as f32 - 20.0) * 0.05);
                }
            }
            let x: Vec<f32> = (0..in_dim)
                .map(|i| (((i * 19 + 3) % 29) as f32 - 14.0) * 0.1)
                .collect();

            let q4 = QuantizedMatrix::from_f32_q4(&w, out_dim, in_dim)?;
            let QuantizedStorage::Q4 {
                blocks,
                blocks_per_row,
            } = &q4.storage
            else {
                return Err("expected Q4 storage".into());
            };

            let mut q_scratch = vec![0_i8; in_dim];
            let mut got = vec![0.0_f32; out_dim];
            q4.matvec_into(&x, &mut q_scratch, &mut got);

            let mut qx_ref = vec![0_i8; in_dim];
            let mut x_scales = vec![0.0_f32; *blocks_per_row];
            let mut x_bias = vec![0.0_f32; *blocks_per_row];
            let _ = quantize_q8_blocks_into(&x, &mut qx_ref, &mut x_scales, &mut x_bias);

            for row in 0..out_dim {
                let row_blocks = &blocks[row * *blocks_per_row..(row + 1) * *blocks_per_row];
                let expected = dot_q4_row_scalar(row_blocks, &qx_ref, &x_scales, &x_bias, in_dim);
                let diff = (got[row] - expected).abs();
                assert!(
                    diff < 1e-3,
                    "in_dim={in_dim}, row={row}: got={} vs expected={} (diff={diff})",
                    got[row],
                    expected
                );
            }
        }
        Ok(())
    }

    #[test]
    fn q4_sparse_argmax_and_scores_match_full_matvec() -> Result<(), Box<dyn std::error::Error>> {
        let out_dim = 128;
        let in_dim = 96;
        let mut w = Vec::with_capacity(out_dim * in_dim);
        for r in 0..out_dim {
            for c in 0..in_dim {
                w.push((((r * 29 + c * 7) % 101) as f32 - 50.0) * 0.02);
            }
        }
        let x: Vec<f32> = (0..in_dim).map(|i| ((i as f32) * 0.31).sin()).collect();

        let q4 = QuantizedMatrix::from_f32_q4(&w, out_dim, in_dim)?;
        let mut q_scratch = vec![0_i8; in_dim];
        let mut full = vec![0.0_f32; out_dim];
        q4.matvec_into(&x, &mut q_scratch, &mut full);

        let subset = [3_usize, 17, 42, 64, 99, 127];
        let mut sparse_scores = Vec::new();
        q4.scores_for_rows(&x, &subset, &mut q_scratch, &mut sparse_scores);
        for (&row, &score) in subset.iter().zip(&sparse_scores) {
            assert!((score - full[row]).abs() < 1e-4);
        }

        let winner = q4
            .argmax_rows(&x, &subset, &mut q_scratch)
            .ok_or("expected winner")?;
        let expected_winner = subset
            .iter()
            .copied()
            .max_by(|&a, &b| full[a].total_cmp(&full[b]).then_with(|| b.cmp(&a)))
            .ok_or("non-empty subset")?;
        assert_eq!(usize::try_from(winner)?, expected_winner);
        Ok(())
    }

    #[test]
    fn matmul4_matches_four_matvecs_for_w8_and_q4() -> Result<(), Box<dyn std::error::Error>> {
        let out_dim = 512;
        let in_dim = 768;
        let mut w = Vec::with_capacity(out_dim * in_dim);
        for r in 0..out_dim {
            for c in 0..in_dim {
                w.push((((r * 23 + c * 11) % 79) as f32 - 39.0) * 0.012);
            }
        }
        let xs: Vec<Vec<f32>> = (0..4)
            .map(|k| {
                (0..in_dim)
                    .map(|i| (((i * (17 + k * 5) + k * 13) % 53) as f32 - 26.0) * 0.04)
                    .collect()
            })
            .collect();

        for format in [QuantFormat::W8, QuantFormat::Q4] {
            let mat = QuantizedMatrix::from_f32_with_format(&w, out_dim, in_dim, format)?;

            let mut ref_outs = vec![vec![0.0_f32; out_dim]; 4];
            let mut q_single = vec![0_i8; in_dim];
            for k in 0..4 {
                mat.matvec_into(&xs[k], &mut q_single, &mut ref_outs[k]);
            }

            let mut q0 = vec![0_i8; in_dim];
            let mut q1 = vec![0_i8; in_dim];
            let mut q2 = vec![0_i8; in_dim];
            let mut q3 = vec![0_i8; in_dim];
            let mut o0 = vec![0.0_f32; out_dim];
            let mut o1 = vec![0.0_f32; out_dim];
            let mut o2 = vec![0.0_f32; out_dim];
            let mut o3 = vec![0.0_f32; out_dim];

            mat.matmul4_into(
                [&xs[0], &xs[1], &xs[2], &xs[3]],
                [&mut q0, &mut q1, &mut q2, &mut q3],
                [&mut o0, &mut o1, &mut o2, &mut o3],
            );

            for (k, got) in [&o0, &o1, &o2, &o3].iter().enumerate() {
                for row in 0..out_dim {
                    let diff = (got[row] - ref_outs[k][row]).abs();
                    assert!(
                        diff < 1e-4,
                        "{format:?} k={k} row={row}: got={} vs ref={} (diff={diff})",
                        got[row],
                        ref_outs[k][row]
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn q3_dot_matches_dequantized_f64_reference_scalar_and_avx2() {
        let d = 1024;
        let mut seed = 7;
        let w: Vec<f32> = (0..d).map(|_| lcg(&mut seed) * 0.3).collect();
        let x: Vec<f32> = (0..d).map(|_| lcg(&mut seed)).collect();
        let blocks = quantize_row_q3(&w);
        let deq = dequant_row(&blocks, d);
        let (qx, xs, xb) = quant_x(&x);

        // referência: sum(deq(w) * x_quantizado) em f64
        let mut reference = 0.0_f64;
        for (i, &wd) in deq.iter().enumerate() {
            reference += f64::from(wd) * f64::from(qx[i]) * f64::from(xs[i / 32]);
        }
        let scalar = dot_q3_row_scalar(&blocks, &qx, &xs, &xb, 1.0);
        let fast = dot_q3_row(&blocks, &qx, &xs, &xb, 1.0);
        println!("ref={reference:.5} scalar={scalar:.5} avx2={fast:.5}");
        assert!(
            (f64::from(scalar) - reference).abs() < 2e-3,
            "scalar vs ref"
        );
        assert!((f64::from(fast) - reference).abs() < 2e-3, "avx2 vs ref");

        // erro de quantização dos pesos (relativo ao RMS)
        let rms = (w.iter().map(|v| v * v).sum::<f32>() / d as f32).sqrt();
        let err = (w
            .iter()
            .zip(&deq)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / d as f32)
            .sqrt();
        println!(
            "erro RMS relativo do Q3 (escala = max/3,5): {:.3}",
            err / rms
        );
    }

    #[test]
    fn q3_bias_variants_are_consistent() {
        // x_bias do Q4 (8*scale*sum) com bias_scale 0.5 deve dar o mesmo que o x_bias do Q3 (4*...) com 1.0
        let d = 256;
        let mut seed = 3;
        let w: Vec<f32> = (0..d).map(|_| lcg(&mut seed)).collect();
        let x: Vec<f32> = (0..d).map(|_| lcg(&mut seed)).collect();
        let blocks = quantize_row_q3(&w);
        let (qx, xs, xb4) = quant_x(&x);
        let xb8: Vec<f32> = xb4.iter().map(|b| b * 2.0).collect();
        let a = dot_q3_row(&blocks, &qx, &xs, &xb4, 1.0);
        let b = dot_q3_row(&blocks, &qx, &xs, &xb8, 0.5);
        assert!((a - b).abs() < 1e-4);
    }

    #[test]
    fn q3_requires_in_dim_multiple_of_64_or_panics() {
        // in_dim = 96 (ex.: LoRA): 2 blocos Q3 pedem 128 entradas e 4 escalas; o Q8 de 96 só tem 3 blocos
        let w = vec![0.1_f32; 96];
        let blocks = quantize_row_q3(&w);
        let (qx, xs, xb) = quant_x(&vec![0.5_f32; 96]);
        let r = std::panic::catch_unwind(|| dot_q3_row(&blocks, &qx, &xs, &xb, 1.0));
        println!("in_dim=96 -> panic: {}", r.is_err());
        assert!(r.is_err());
    }

    #[test]
    fn q3_tiny_blocks_flush_to_zero() {
        let w = vec![1.0e-7_f32; 64]; // max/3.5 ~ 2.9e-8 < menor subnormal f16 (~6e-8)
        let blocks = quantize_row_q3(&w);
        println!("scale_f16 = {:#06x}", blocks[0].scale_f16);
        assert_eq!(blocks[0].scale_f16, 0);
    }

    #[test]
    fn fused_matvec_equals_plain_for_non_dividing_chunks() {
        let (out, inn) = (1030, 768); // > limiar paralelo; 1030 nao divide por 100
        for (fmt, m) in mats(out, inn) {
            let x = input(inn, 1);
            let mut q = vec![0_i8; inn];
            let mut plain = vec![0.0_f32; out];
            m.matvec_into(&x, &mut q, &mut plain);

            let chunk_rows = 100;
            let n_chunks = out.div_ceil(chunk_rows);
            let mut partials: Vec<Box<[f32]>> = (0..n_chunks)
                .map(|_| vec![0.0_f32; chunk_rows].into_boxed_slice())
                .collect();
            let mut fused = vec![0.0_f32; out];
            let filled = m.matvec_fused_chunks(
                &x,
                &mut q,
                &mut fused,
                chunk_rows,
                &mut partials,
                |_, chunk, partial| {
                    partial[..chunk.len()].copy_from_slice(chunk);
                },
            );
            assert_eq!(filled, n_chunks, "{fmt:?}");
            assert_eq!(plain, fused, "{fmt:?}: saida diverge");
            let rebuilt: Vec<f32> = partials
                .iter()
                .enumerate()
                .flat_map(|(i, p)| p[..chunk_rows.min(out - i * chunk_rows)].to_vec())
                .collect();
            assert_eq!(plain, rebuilt, "{fmt:?}: parciais divergem");
        }
    }

    #[test]
    fn fused_matvec_all_zero_input_leaves_out_stale() {
        let (out, inn) = (1030, 768);
        for (fmt, m) in mats(out, inn) {
            let x = vec![0.0_f32; inn];
            let mut q = vec![0_i8; inn];
            let mut fused = vec![7.0_f32; out];
            let mut partials: Vec<Box<[f32]>> = (0..out.div_ceil(100))
                .map(|_| vec![0.0; 100].into_boxed_slice())
                .collect();
            let filled =
                m.matvec_fused_chunks(&x, &mut q, &mut fused, 100, &mut partials, |_, _, _| {});
            assert_eq!(filled, 0);
            // contrato: `out` NAO e zerado (diferente de matvec_into)
            assert!(fused.iter().all(|&v| v == 7.0), "{fmt:?}: out foi alterado");
        }
    }

    #[test]
    fn fused_matmul4_equals_plain_and_handles_mixed_zero_tokens() {
        let (out, inn) = (1030, 768);
        for (fmt, m) in mats(out, inn) {
            let xs = [
                input(inn, 1),
                vec![0.0_f32; inn],
                input(inn, 3),
                input(inn, 4),
            ];
            let xr = [&xs[0][..], &xs[1][..], &xs[2][..], &xs[3][..]];
            let mut qs = [
                vec![0_i8; inn],
                vec![0_i8; inn],
                vec![0_i8; inn],
                vec![0_i8; inn],
            ];
            let mut plain = [
                vec![0.0_f32; out],
                vec![0.0_f32; out],
                vec![0.0_f32; out],
                vec![0.0_f32; out],
            ];
            {
                let [q0, q1, q2, q3] = &mut qs;
                let [p0, p1, p2, p3] = &mut plain;
                m.matmul4_into(xr, [q0, q1, q2, q3], [p0, p1, p2, p3]);
            }
            let chunk_rows = 100;
            let n_chunks = out.div_ceil(chunk_rows);
            let mut partials: Vec<[Box<[f32]>; 4]> = (0..n_chunks)
                .map(|_| std::array::from_fn(|_| vec![0.0_f32; chunk_rows].into_boxed_slice()))
                .collect();
            let mut fused = [
                vec![9.0_f32; out],
                vec![9.0_f32; out],
                vec![9.0_f32; out],
                vec![9.0_f32; out],
            ];
            let filled = {
                let [q0, q1, q2, q3] = &mut qs;
                let [f0, f1, f2, f3] = &mut fused;
                m.matmul4_fused_chunks(
                    xr,
                    [q0, q1, q2, q3],
                    [f0, f1, f2, f3],
                    chunk_rows,
                    &mut partials,
                    |_, _, _| {},
                )
            };
            assert_eq!(filled, n_chunks, "{fmt:?}");
            for k in 0..4 {
                assert_eq!(plain[k], fused[k], "{fmt:?}: token {k} diverge");
            }
            assert!(
                fused[1].iter().all(|&v| v == 0.0),
                "{fmt:?}: token nulo deve dar 0"
            );
        }
    }

    #[test]
    fn spawn_in_scope_equals_plain() {
        let (out, inn) = (1030, 768);
        for (fmt, m) in mats(out, inn) {
            let x = input(inn, 5);
            let mut q = vec![0_i8; inn];
            let mut plain = vec![0.0_f32; out];
            m.matvec_into(&x, &mut q, &mut plain);

            let mut prep = PreparedInput::new(inn);
            m.prepare_input(&x, &mut prep);
            let mut spawned = vec![0.0_f32; out];
            rayon::scope(|s| m.spawn_matvec_in_scope(s, &prep, &mut spawned, 128));
            assert_eq!(plain, spawned, "{fmt:?}");
        }
    }

    #[test]
    #[should_panic(expected = "PreparedInput format mismatch")]
    fn prepared_input_from_other_format_is_rejected() {
        let (out, inn) = (512, 768);
        let ms = mats(out, inn);
        let (w8, q4) = (&ms[0].1, &ms[1].1);
        let x = input(inn, 7);
        let mut q = vec![0_i8; inn];
        let mut expected = vec![0.0_f32; out];
        q4.matvec_into(&x, &mut q, &mut expected);

        let mut prep = PreparedInput::new(inn);
        w8.prepare_input(&x, &mut prep); // preparado pela matriz W8...
        let mut wrong = vec![1.0_f32; out];
        rayon::scope(|s| q4.spawn_matvec_in_scope(s, &prep, &mut wrong, 128)); // ...usado na Q4
        let max_err = expected
            .iter()
            .zip(&wrong)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        println!("erro maximo ao misturar formatos: {max_err}");
        assert!(max_err > 1e-3, "esperava resultado errado silencioso");
    }

    #[test]
    fn serial_equals_parallel() {
        let (out, inn) = (1030, 768);
        for (fmt, m) in mats(out, inn) {
            let x = input(inn, 9);
            let mut q = vec![0_i8; inn];
            let (mut a, mut b) = (vec![0.0_f32; out], vec![0.0_f32; out]);
            m.matvec_into(&x, &mut q, &mut a);
            m.matvec_serial_into(&x, &mut q, &mut b);
            assert_eq!(a, b, "{fmt:?}");
        }
    }

    #[test]
    fn infinity_in_input_is_silently_turned_into_zeros() {
        let mut x = vec![0.5_f32; 64];
        x[10] = f32::INFINITY;
        let mut q = vec![1_i8; 64];
        let scale = quantize_slice_symmetric(&x, &mut q);
        println!(
            "escala com Inf no vetor: {scale}, quantizado todo zero: {}",
            q.iter().all(|&v| v == 0)
        );
        assert_eq!(scale, 0.0);
        assert!(q.iter().all(|&v| v == 0));
    }
}
