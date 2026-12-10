use crate::{f16_to_f32, f32_to_f16};

/// Quantidade de pesos por bloco na quantização 3-bit planar (`Q3_64`: 26 bytes / 64 pesos = 3,25 bpw).
pub const Q3_BLOCK_SIZE: usize = 64;

/// Bloco compacto de 64 pesos 3-bit (`[-4, +3]` armazenados com offset `+4` em `[0, 7]`).
///
/// Layout planar sem cruzamento de byte (ideal para AVX2):
/// - `qs_low[j]` (`j = 0..16`):
///   - bits `0..2` = 2 bits baixos do peso `j`      (`0..16`)
///   - bits `2..4` = 2 bits baixos do peso `j + 16` (`16..32`)
///   - bits `4..6` = 2 bits baixos do peso `j + 32` (`32..48`)
///   - bits `6..8` = 2 bits baixos do peso `j + 48` (`48..64`)
/// - `qs_hi[i / 8]`: bit `(i % 8)` = bit alto (bit 2) do peso `i` (`0..64`).
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct Q3Block {
    pub scale_f16: u16,
    pub qs_low: [u8; 16],
    pub qs_hi: [u8; 8],
}

const _: () = assert!(std::mem::size_of::<Q3Block>() == 26);

/// Quantiza uma linha de `f32` em blocos `Q3Block` (`[-4, +3]` com offset `+4`).
/// Se `weights.len()` não for múltiplo de 64, o bloco final é preenchido com zeros.
#[must_use]
pub fn quantize_row_q3(weights: &[f32]) -> Vec<Q3Block> {
    let n_blocks = weights.len().div_ceil(Q3_BLOCK_SIZE);
    let mut out = Vec::with_capacity(n_blocks);

    for b in 0..n_blocks {
        let start = b * Q3_BLOCK_SIZE;
        let end = (start + Q3_BLOCK_SIZE).min(weights.len());
        let mut buf = [0.0_f32; Q3_BLOCK_SIZE];
        buf[..end - start].copy_from_slice(&weights[start..end]);

        let mut max_abs = 0.0_f32;
        for &w in &buf {
            let a = w.abs();
            if a > max_abs {
                max_abs = a;
            }
        }

        let (scale_f16, inv_scale) = if max_abs == 0.0 {
            (0_u16, 0.0_f32)
        } else {
            let s_f16 = f32_to_f16(max_abs / 3.5);
            let s_real = f16_to_f32(s_f16);
            if s_real == 0.0 {
                (0_u16, 0.0_f32)
            } else {
                (s_f16, 1.0 / s_real)
            }
        };

        let mut q = [4_u8; Q3_BLOCK_SIZE];
        if inv_scale != 0.0 {
            for (dst, &w) in q.iter_mut().zip(buf.iter()) {
                #[allow(clippy::cast_possible_truncation)]
                let code = (w * inv_scale).round().clamp(-4.0, 3.0) as i32 + 4;
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                {
                    *dst = code as u8;
                }
            }
        }

        let mut qs_low = [0_u8; 16];
        for j in 0..16 {
            qs_low[j] = (q[j] & 0x03)
                | ((q[j + 16] & 0x03) << 2)
                | ((q[j + 32] & 0x03) << 4)
                | ((q[j + 48] & 0x03) << 6);
        }

        let mut qs_hi = [0_u8; 8];
        for (i, &code) in q.iter().enumerate() {
            if (code & 0x04) != 0 {
                qs_hi[i >> 3] |= 1_u8 << (i & 7);
            }
        }

        out.push(Q3Block {
            scale_f16,
            qs_low,
            qs_hi,
        });
    }
    out
}

/// Produto escalar `Q3_64 × Q8_32` de uma linha.
///
/// `x_scales` e `x_bias` têm 1 entrada por sub-bloco de 32 elementos (`len >= blocks.len() * 2`).
/// O resultado computa `sum(w_u3 * qx * w_scale * x_scale) - bias_scale * sum(w_scale * x_bias)`.
/// - Se `x_bias[sub] = 4.0 * x_scales[sub] * sum_32(qx)`, passe `bias_scale = 1.0`.
/// - Se reutilizar `x_bias` do `Q4_0` (`8.0 * x_scales[sub] * sum_32(qx)`), passe `bias_scale = 0.5`.
#[inline]
#[must_use]
pub fn dot_q3_row(
    row_blocks: &[Q3Block],
    qx: &[i8],
    x_scales: &[f32],
    x_bias: &[f32],
    bias_scale: f32,
) -> f32 {
    assert!(qx.len() >= row_blocks.len() * Q3_BLOCK_SIZE);
    assert!(x_scales.len() >= row_blocks.len() * 2);
    assert!(x_bias.len() >= row_blocks.len() * 2);

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            // SAFETY: AVX2, FMA e F16C verificados em runtime e limites validados acima.
            return unsafe {
                dot_q3_row_avx2::<false>(row_blocks, qx, x_scales, x_bias, bias_scale)
            };
        }
    }
    dot_q3_row_scalar(row_blocks, qx, x_scales, x_bias, bias_scale)
}

/// Calcula uma faixa contígua de linhas `Q3_64` (`out_slice[i] = row(row0 + i) · x`),
/// checando CPUID uma única vez e aplicando `PREFETCHNTA` quando `use_nta = true`.
#[allow(clippy::too_many_arguments)]
pub fn compute_q3_row_range(
    blocks: &[Q3Block],
    blocks_per_row: usize,
    row0: usize,
    out_slice: &mut [f32],
    qx: &[i8],
    x_scales: &[f32],
    x_bias: &[f32],
    bias_scale: f32,
    use_nta: bool,
) {
    assert!(qx.len() >= blocks_per_row * Q3_BLOCK_SIZE);
    assert!(x_scales.len() >= blocks_per_row * 2);
    assert!(x_bias.len() >= blocks_per_row * 2);
    assert!(
        row0.saturating_add(out_slice.len())
            .saturating_mul(blocks_per_row)
            <= blocks.len()
    );

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            // SAFETY: AVX2, FMA e F16C verificados em runtime e limites validados acima.
            unsafe {
                if use_nta {
                    compute_q3_row_range_avx2::<true>(
                        blocks,
                        blocks_per_row,
                        row0,
                        out_slice,
                        qx,
                        x_scales,
                        x_bias,
                        bias_scale,
                    );
                } else {
                    compute_q3_row_range_avx2::<false>(
                        blocks,
                        blocks_per_row,
                        row0,
                        out_slice,
                        qx,
                        x_scales,
                        x_bias,
                        bias_scale,
                    );
                }
            }
            return;
        }
    }

    let _ = use_nta;
    for (i, dst) in out_slice.iter_mut().enumerate() {
        let off = (row0 + i) * blocks_per_row;
        *dst = dot_q3_row_scalar(
            &blocks[off..off + blocks_per_row],
            qx,
            x_scales,
            x_bias,
            bias_scale,
        );
    }
}

/// Calcula uma faixa contígua de linhas `Q3_64` para 4 vetores de entrada simultâneos (`matmul4_into`),
/// lendo e desempacotando cada `Q3Block` da RAM uma única vez para os 4 tokens.
#[allow(clippy::too_many_arguments)]
pub fn compute_q3_row_range_x4(
    blocks: &[Q3Block],
    blocks_per_row: usize,
    row0: usize,
    out_slices: [&mut [f32]; 4],
    qxs: [&[i8]; 4],
    x_scales: [&[f32]; 4],
    x_biases: [&[f32]; 4],
    bias_scale: f32,
    use_nta: bool,
) {
    let n_rows = out_slices[0].len();
    assert!(out_slices.iter().all(|s| s.len() == n_rows));
    assert!(
        qxs.iter()
            .all(|q| q.len() >= blocks_per_row * Q3_BLOCK_SIZE)
    );
    assert!(x_scales.iter().all(|s| s.len() >= blocks_per_row * 2));
    assert!(x_biases.iter().all(|b| b.len() >= blocks_per_row * 2));
    assert!(row0.saturating_add(n_rows).saturating_mul(blocks_per_row) <= blocks.len());

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            // SAFETY: AVX2, FMA e F16C verificados em runtime e limites validados acima.
            unsafe {
                if use_nta {
                    compute_q3_row_range_x4_avx2::<true>(
                        blocks,
                        blocks_per_row,
                        row0,
                        out_slices,
                        qxs,
                        x_scales,
                        x_biases,
                        bias_scale,
                    );
                } else {
                    compute_q3_row_range_x4_avx2::<false>(
                        blocks,
                        blocks_per_row,
                        row0,
                        out_slices,
                        qxs,
                        x_scales,
                        x_biases,
                        bias_scale,
                    );
                }
            }
            return;
        }
    }

    let _ = use_nta;
    let [o0, o1, o2, o3] = out_slices;
    for i in 0..n_rows {
        let off = (row0 + i) * blocks_per_row;
        let row = &blocks[off..off + blocks_per_row];
        let vals = dot_q3_row_x4_scalar(row, qxs, x_scales, x_biases, bias_scale);
        o0[i] = vals[0];
        o1[i] = vals[1];
        o2[i] = vals[2];
        o3[i] = vals[3];
    }
}

/// Referência escalar exata do produto escalar `Q3_64 × Q8_32`.
#[must_use]
pub fn dot_q3_row_scalar(
    row_blocks: &[Q3Block],
    qx: &[i8],
    x_scales: &[f32],
    x_bias: &[f32],
    bias_scale: f32,
) -> f32 {
    let mut acc = 0.0_f32;
    let mut acc_bias = 0.0_f32;

    for (b_idx, blk) in row_blocks.iter().enumerate() {
        let w_scale = f16_to_f32(blk.scale_f16);
        let x_base = b_idx * Q3_BLOCK_SIZE;
        let sub = b_idx * 2;

        let mut dot0 = 0_i32;
        let mut dot1 = 0_i32;

        for j in 0..16 {
            let low = blk.qs_low[j];

            let w0 = i32::from(low & 0x03) | (i32::from((blk.qs_hi[j >> 3] >> (j & 7)) & 1) << 2);
            let i1 = j + 16;
            let w1 = i32::from((low >> 2) & 0x03)
                | (i32::from((blk.qs_hi[i1 >> 3] >> (i1 & 7)) & 1) << 2);
            let i2 = j + 32;
            let w2 = i32::from((low >> 4) & 0x03)
                | (i32::from((blk.qs_hi[i2 >> 3] >> (i2 & 7)) & 1) << 2);
            let i3 = j + 48;
            let w3 = i32::from((low >> 6) & 0x03)
                | (i32::from((blk.qs_hi[i3 >> 3] >> (i3 & 7)) & 1) << 2);

            dot0 += w0 * i32::from(qx[x_base + j]) + w1 * i32::from(qx[x_base + i1]);
            dot1 += w2 * i32::from(qx[x_base + i2]) + w3 * i32::from(qx[x_base + i3]);
        }

        acc += w_scale * (x_scales[sub] * (dot0 as f32) + x_scales[sub + 1] * (dot1 as f32));
        acc_bias += w_scale * (x_bias[sub] + x_bias[sub + 1]);
    }

    acc - bias_scale * acc_bias
}

/// Referência escalar exata `Q3_64 × 4` vetores de entrada.
#[must_use]
pub fn dot_q3_row_x4_scalar(
    row_blocks: &[Q3Block],
    qxs: [&[i8]; 4],
    x_scales: [&[f32]; 4],
    x_biases: [&[f32]; 4],
    bias_scale: f32,
) -> [f32; 4] {
    [
        dot_q3_row_scalar(row_blocks, qxs[0], x_scales[0], x_biases[0], bias_scale),
        dot_q3_row_scalar(row_blocks, qxs[1], x_scales[1], x_biases[1], bias_scale),
        dot_q3_row_scalar(row_blocks, qxs[2], x_scales[2], x_biases[2], bias_scale),
        dot_q3_row_scalar(row_blocks, qxs[3], x_scales[3], x_biases[3], bias_scale),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn compute_q3_row_range_avx2<const USE_NTA: bool>(
    blocks: &[Q3Block],
    blocks_per_row: usize,
    row0: usize,
    out_slice: &mut [f32],
    qx: &[i8],
    x_scales: &[f32],
    x_bias: &[f32],
    bias_scale: f32,
) {
    for (i, dst) in out_slice.iter_mut().enumerate() {
        let off = (row0 + i) * blocks_per_row;
        // SAFETY: limites garantidos pelos `assert!` em `compute_q3_row_range`.
        *dst = unsafe {
            dot_q3_row_avx2::<USE_NTA>(
                blocks.get_unchecked(off..off + blocks_per_row),
                qx,
                x_scales,
                x_bias,
                bias_scale,
            )
        };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn compute_q3_row_range_x4_avx2<const USE_NTA: bool>(
    blocks: &[Q3Block],
    blocks_per_row: usize,
    row0: usize,
    out_slices: [&mut [f32]; 4],
    qxs: [&[i8]; 4],
    x_scales: [&[f32]; 4],
    x_biases: [&[f32]; 4],
    bias_scale: f32,
) {
    let [o0, o1, o2, o3] = out_slices;
    for i in 0..o0.len() {
        let off = (row0 + i) * blocks_per_row;
        // SAFETY: limites garantidos pelos `assert!` em `compute_q3_row_range_x4`.
        let vals = unsafe {
            dot_q3_row_x4_avx2::<USE_NTA>(
                blocks.get_unchecked(off..off + blocks_per_row),
                qxs,
                x_scales,
                x_biases,
                bias_scale,
            )
        };
        o0[i] = vals[0];
        o1[i] = vals[1];
        o2[i] = vals[2];
        o3[i] = vals[3];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi128 = _mm256_extractf128_ps::<1>(v);
    let lo128 = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo128, hi128);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q3_row_avx2<const USE_NTA: bool>(
    row_blocks: &[Q3Block],
    qx: &[i8],
    x_scales: &[f32],
    x_bias: &[f32],
    bias_scale: f32,
) -> f32 {
    use std::arch::x86_64::*;

    const NTA_LOOKAHEAD_BLOCKS: usize = 8; // 8 * 26 = 208 bytes à frente

    // SAFETY: `avx2`, `fma` e `f16c` garantidos por `#[target_feature]`; limites validados pelo chamador.
    unsafe {
        let mask03_128 = _mm_set1_epi8(0x03);
        let ones16 = _mm256_set1_epi16(1);
        let four8 = _mm256_set1_epi8(4);

        let shuf_hi = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3,
            3, 3, 3,
        );
        let bit_mask = _mm256_setr_epi8(
            1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64,
            -128, 1, 2, 4, 8, 16, 32, 64, -128,
        );

        let mut acc_vec = _mm256_setzero_ps();
        let mut acc_bias = 0.0_f32;
        let x_ptr = qx.as_ptr();
        let n_blocks = row_blocks.len();

        for (b_idx, blk) in row_blocks.iter().enumerate() {
            if USE_NTA && b_idx + NTA_LOOKAHEAD_BLOCKS < n_blocks {
                _mm_prefetch::<_MM_HINT_NTA>(
                    row_blocks
                        .as_ptr()
                        .add(b_idx + NTA_LOOKAHEAD_BLOCKS)
                        .cast::<i8>(),
                );
            }

            let w_scale = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(blk.scale_f16))));
            let sub = b_idx * 2;
            let c0 = w_scale * *x_scales.get_unchecked(sub);
            let c1 = w_scale * *x_scales.get_unchecked(sub + 1);

            let raw_low = _mm_loadu_si128(blk.qs_low.as_ptr().cast::<__m128i>());
            let lo0 = _mm_and_si128(raw_low, mask03_128);
            let lo1 = _mm_and_si128(_mm_srli_epi16::<2>(raw_low), mask03_128);
            let lo2 = _mm_and_si128(_mm_srli_epi16::<4>(raw_low), mask03_128);
            let lo3 = _mm_and_si128(_mm_srli_epi16::<6>(raw_low), mask03_128);

            let hi_bits0 =
                i32::from_le_bytes([blk.qs_hi[0], blk.qs_hi[1], blk.qs_hi[2], blk.qs_hi[3]]);
            let hi_bits1 =
                i32::from_le_bytes([blk.qs_hi[4], blk.qs_hi[5], blk.qs_hi[6], blk.qs_hi[7]]);

            let s0 = _mm256_shuffle_epi8(_mm256_set1_epi32(hi_bits0), shuf_hi);
            let h0 = _mm256_and_si256(
                _mm256_cmpeq_epi8(_mm256_and_si256(s0, bit_mask), bit_mask),
                four8,
            );
            let w_0_32 = _mm256_or_si256(_mm256_set_m128i(lo1, lo0), h0);

            let s1 = _mm256_shuffle_epi8(_mm256_set1_epi32(hi_bits1), shuf_hi);
            let h1 = _mm256_and_si256(
                _mm256_cmpeq_epi8(_mm256_and_si256(s1, bit_mask), bit_mask),
                four8,
            );
            let w_32_64 = _mm256_or_si256(_mm256_set_m128i(lo3, lo2), h1);

            let x_off = x_ptr.add(b_idx * Q3_BLOCK_SIZE);
            let x0 = _mm256_loadu_si256(x_off.cast::<__m256i>());
            let x1 = _mm256_loadu_si256(x_off.add(32).cast::<__m256i>());

            let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(w_0_32, x0), ones16);
            let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(w_32_64, x1), ones16);

            acc_vec = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(c0), acc_vec);
            acc_vec = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(c1), acc_vec);

            acc_bias += w_scale * (*x_bias.get_unchecked(sub) + *x_bias.get_unchecked(sub + 1));
        }

        hsum256_ps(acc_vec) - bias_scale * acc_bias
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_q3_row_x4_avx2<const USE_NTA: bool>(
    row_blocks: &[Q3Block],
    qxs: [&[i8]; 4],
    x_scales: [&[f32]; 4],
    x_biases: [&[f32]; 4],
    bias_scale: f32,
) -> [f32; 4] {
    use std::arch::x86_64::*;

    const NTA_LOOKAHEAD_BLOCKS: usize = 8;

    // SAFETY: `avx2`, `fma` e `f16c` garantidos por `#[target_feature]`; limites validados pelo chamador.
    unsafe {
        let mask03_128 = _mm_set1_epi8(0x03);
        let ones16 = _mm256_set1_epi16(1);
        let four8 = _mm256_set1_epi8(4);

        let shuf_hi = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3,
            3, 3, 3,
        );
        let bit_mask = _mm256_setr_epi8(
            1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64,
            -128, 1, 2, 4, 8, 16, 32, 64, -128,
        );

        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut b0 = 0.0_f32;
        let mut b1 = 0.0_f32;
        let mut b2 = 0.0_f32;
        let mut b3 = 0.0_f32;

        let xp0 = qxs[0].as_ptr();
        let xp1 = qxs[1].as_ptr();
        let xp2 = qxs[2].as_ptr();
        let xp3 = qxs[3].as_ptr();
        let n_blocks = row_blocks.len();

        for (b_idx, blk) in row_blocks.iter().enumerate() {
            if USE_NTA && b_idx + NTA_LOOKAHEAD_BLOCKS < n_blocks {
                _mm_prefetch::<_MM_HINT_NTA>(
                    row_blocks
                        .as_ptr()
                        .add(b_idx + NTA_LOOKAHEAD_BLOCKS)
                        .cast::<i8>(),
                );
            }

            let w_scale = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(blk.scale_f16))));
            let sub = b_idx * 2;
            let x_off = b_idx * Q3_BLOCK_SIZE;

            let raw_low = _mm_loadu_si128(blk.qs_low.as_ptr().cast::<__m128i>());
            let lo0 = _mm_and_si128(raw_low, mask03_128);
            let lo1 = _mm_and_si128(_mm_srli_epi16::<2>(raw_low), mask03_128);
            let lo2 = _mm_and_si128(_mm_srli_epi16::<4>(raw_low), mask03_128);
            let lo3 = _mm_and_si128(_mm_srli_epi16::<6>(raw_low), mask03_128);

            // Metade baixa (pesos 0..32) aplicada aos 4 tokens
            let hi_bits0 =
                i32::from_le_bytes([blk.qs_hi[0], blk.qs_hi[1], blk.qs_hi[2], blk.qs_hi[3]]);
            let s0 = _mm256_shuffle_epi8(_mm256_set1_epi32(hi_bits0), shuf_hi);
            let h0 = _mm256_and_si256(
                _mm256_cmpeq_epi8(_mm256_and_si256(s0, bit_mask), bit_mask),
                four8,
            );
            let w_lo = _mm256_or_si256(_mm256_set_m128i(lo1, lo0), h0);

            let p0_0 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(w_lo, _mm256_loadu_si256(xp0.add(x_off).cast::<__m256i>())),
                ones16,
            );
            let p1_0 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(w_lo, _mm256_loadu_si256(xp1.add(x_off).cast::<__m256i>())),
                ones16,
            );
            let p2_0 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(w_lo, _mm256_loadu_si256(xp2.add(x_off).cast::<__m256i>())),
                ones16,
            );
            let p3_0 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(w_lo, _mm256_loadu_si256(xp3.add(x_off).cast::<__m256i>())),
                ones16,
            );

            acc0 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(p0_0),
                _mm256_set1_ps(w_scale * *x_scales[0].get_unchecked(sub)),
                acc0,
            );
            acc1 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(p1_0),
                _mm256_set1_ps(w_scale * *x_scales[1].get_unchecked(sub)),
                acc1,
            );
            acc2 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(p2_0),
                _mm256_set1_ps(w_scale * *x_scales[2].get_unchecked(sub)),
                acc2,
            );
            acc3 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(p3_0),
                _mm256_set1_ps(w_scale * *x_scales[3].get_unchecked(sub)),
                acc3,
            );

            // Metade alta (pesos 32..64) aplicada aos 4 tokens
            let hi_bits1 =
                i32::from_le_bytes([blk.qs_hi[4], blk.qs_hi[5], blk.qs_hi[6], blk.qs_hi[7]]);
            let s1 = _mm256_shuffle_epi8(_mm256_set1_epi32(hi_bits1), shuf_hi);
            let h1 = _mm256_and_si256(
                _mm256_cmpeq_epi8(_mm256_and_si256(s1, bit_mask), bit_mask),
                four8,
            );
            let w_hi = _mm256_or_si256(_mm256_set_m128i(lo3, lo2), h1);

            let x_off1 = x_off + 32;
            let p0_1 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(w_hi, _mm256_loadu_si256(xp0.add(x_off1).cast::<__m256i>())),
                ones16,
            );
            let p1_1 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(w_hi, _mm256_loadu_si256(xp1.add(x_off1).cast::<__m256i>())),
                ones16,
            );
            let p2_1 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(w_hi, _mm256_loadu_si256(xp2.add(x_off1).cast::<__m256i>())),
                ones16,
            );
            let p3_1 = _mm256_madd_epi16(
                _mm256_maddubs_epi16(w_hi, _mm256_loadu_si256(xp3.add(x_off1).cast::<__m256i>())),
                ones16,
            );

            acc0 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(p0_1),
                _mm256_set1_ps(w_scale * *x_scales[0].get_unchecked(sub + 1)),
                acc0,
            );
            acc1 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(p1_1),
                _mm256_set1_ps(w_scale * *x_scales[1].get_unchecked(sub + 1)),
                acc1,
            );
            acc2 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(p2_1),
                _mm256_set1_ps(w_scale * *x_scales[2].get_unchecked(sub + 1)),
                acc2,
            );
            acc3 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(p3_1),
                _mm256_set1_ps(w_scale * *x_scales[3].get_unchecked(sub + 1)),
                acc3,
            );

            b0 += w_scale * (*x_biases[0].get_unchecked(sub) + *x_biases[0].get_unchecked(sub + 1));
            b1 += w_scale * (*x_biases[1].get_unchecked(sub) + *x_biases[1].get_unchecked(sub + 1));
            b2 += w_scale * (*x_biases[2].get_unchecked(sub) + *x_biases[2].get_unchecked(sub + 1));
            b3 += w_scale * (*x_biases[3].get_unchecked(sub) + *x_biases[3].get_unchecked(sub + 1));
        }

        [
            hsum256_ps(acc0) - bias_scale * b0,
            hsum256_ps(acc1) - bias_scale * b1,
            hsum256_ps(acc2) - bias_scale * b2,
            hsum256_ps(acc3) - bias_scale * b3,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q3_avx2_x1_and_x4_match_scalar() {
        let rows = 8;
        let d = 2048;
        let blocks_per_row = d / Q3_BLOCK_SIZE;
        let mut all_blocks = Vec::with_capacity(rows * blocks_per_row);
        for r in 0..rows {
            let weights: Vec<f32> = (0..d)
                .map(|i| (((r * d + i) as f32 * 0.37).sin()) * 0.8)
                .collect();
            all_blocks.extend(quantize_row_q3(&weights));
        }

        let n_sub = d / 32;
        let qxs: [Vec<i8>; 4] = std::array::from_fn(|t| {
            (0..d)
                .map(|i| ((((i * (29 + t * 7) + 11 * t) % 255) as i32) - 127) as i8)
                .collect()
        });
        let scales: [Vec<f32>; 4] = std::array::from_fn(|t| {
            (0..n_sub)
                .map(|s| 0.012 + (t as f32) * 0.004 + (s as f32) * 0.0002)
                .collect()
        });
        // Simula reuso de `x_bias` do Q4 (`8.0 * scale * sum`) com `bias_scale = 0.5`.
        let biases_q4: [Vec<f32>; 4] = std::array::from_fn(|t| {
            (0..n_sub)
                .map(|s| {
                    let sum: i32 = qxs[t][s * 32..(s + 1) * 32]
                        .iter()
                        .map(|&v| i32::from(v))
                        .sum();
                    8.0 * scales[t][s] * (sum as f32)
                })
                .collect()
        });

        let mut out_x1 = vec![0.0_f32; rows];
        compute_q3_row_range(
            &all_blocks,
            blocks_per_row,
            0,
            &mut out_x1,
            &qxs[0],
            &scales[0],
            &biases_q4[0],
            0.5,
            true,
        );

        let mut out_x4: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0_f32; rows]);
        {
            let [o0, o1, o2, o3] = &mut out_x4;
            compute_q3_row_range_x4(
                &all_blocks,
                blocks_per_row,
                0,
                [o0, o1, o2, o3],
                [&qxs[0], &qxs[1], &qxs[2], &qxs[3]],
                [&scales[0], &scales[1], &scales[2], &scales[3]],
                [&biases_q4[0], &biases_q4[1], &biases_q4[2], &biases_q4[3]],
                0.5,
                true,
            );
        }

        for r in 0..rows {
            let row = &all_blocks[r * blocks_per_row..(r + 1) * blocks_per_row];
            let ref_x4 = dot_q3_row_x4_scalar(
                row,
                [&qxs[0], &qxs[1], &qxs[2], &qxs[3]],
                [&scales[0], &scales[1], &scales[2], &scales[3]],
                [&biases_q4[0], &biases_q4[1], &biases_q4[2], &biases_q4[3]],
                0.5,
            );
            assert!(
                (out_x1[r] - ref_x4[0]).abs() < 1e-3,
                "x1 row {r}: got={} ref={}",
                out_x1[r],
                ref_x4[0]
            );
            for t in 0..4 {
                assert!(
                    (out_x4[t][r] - ref_x4[t]).abs() < 1e-3,
                    "x4 row {r} tok {t}: got={} ref={}",
                    out_x4[t][r],
                    ref_x4[t]
                );
            }
        }
    }
}
