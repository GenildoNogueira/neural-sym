//! Kernels SIMD para matrizes W8 (`i8 × i8 -> i32`) em 1 vetor e em lote de 4 vetores (`M × 4`).
//!
//! Usa `vpmovsxbw` + `vpmaddwd` + `vpaddd` (AVX2) e `vmull_s8` + `vpadalq_s16` (NEON),
//! garantindo resultado **bit-a-bit idêntico** ao escalar para toda a faixa `i8::MIN..=i8::MAX`.

/// Produto escalar exato `i8 × i8 -> i32` despachado para AVX2 / NEON / escalar.
#[inline]
#[must_use]
pub fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    assert_eq!(a.len(), b.len());

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 verificado em runtime e comprimentos iguais validados acima.
            return unsafe { dot_i8_avx2(a, b) };
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON é obrigatório em aarch64 e comprimentos foram validados acima.
        return unsafe { dot_i8_neon(a, b) };
    }

    #[cfg(not(target_arch = "aarch64"))]
    dot_i8_scalar(a, b)
}

/// Produto escalar `i8 × i8 -> i32` simultâneo para **4 vetores de entrada**,
/// lendo a linha de pesos `w` **uma única vez**.
#[inline]
#[must_use]
pub fn dot_i8_x4(w: &[i8], xs: [&[i8]; 4]) -> [i32; 4] {
    let n = w.len();
    assert!(xs.iter().all(|x| x.len() >= n));

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 verificado em runtime e limites validados acima.
            return unsafe { dot_i8_x4_avx2(w, xs) };
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON é obrigatório em aarch64 e limites foram validados acima.
        return unsafe { dot_i8_x4_neon(w, xs) };
    }

    #[cfg(not(target_arch = "aarch64"))]
    dot_i8_x4_scalar(w, xs)
}

/// Calcula uma faixa contígua de linhas W8 (`out_slice[i] = (W[row0 + i] · qx) * scales[row] * scale_x`),
/// checando CPUID uma única vez por faixa.
#[allow(clippy::too_many_arguments)]
pub fn compute_w8_row_range(
    data: &[i8],
    scales: &[f32],
    in_dim: usize,
    row0: usize,
    out_slice: &mut [f32],
    qx: &[i8],
    scale_x: f32,
) {
    let count = out_slice.len();
    let row_end = row0.saturating_add(count);
    assert!(qx.len() >= in_dim);
    assert!(scales.len() >= row_end);
    assert!(row_end.saturating_mul(in_dim) <= data.len());

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 verificado em runtime e limites validados acima.
            unsafe {
                compute_w8_row_range_avx2(data, scales, in_dim, row0, out_slice, qx, scale_x);
            }
            return;
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        let qx_in = &qx[..in_dim];
        for (i, dst) in out_slice.iter_mut().enumerate() {
            let row = row0 + i;
            let w_row = &data[row * in_dim..(row + 1) * in_dim];
            // SAFETY: NEON é padrão em aarch64 e limites foram validados acima.
            let acc = unsafe { dot_i8_neon(w_row, qx_in) };
            *dst = (acc as f32) * (scales[row] * scale_x);
        }
        return;
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        let qx_in = &qx[..in_dim];
        for (i, dst) in out_slice.iter_mut().enumerate() {
            let row = row0 + i;
            let w_row = &data[row * in_dim..(row + 1) * in_dim];
            let acc = dot_i8_scalar(w_row, qx_in);
            *dst = (acc as f32) * (scales[row] * scale_x);
        }
    }
}

/// Calcula uma faixa contígua de linhas W8 contra **4 vetores em paralelo** (`M × 4`),
/// lendo cada linha de pesos `data` **uma única vez** e checando CPUID uma única vez por faixa.
#[allow(clippy::too_many_arguments)]
pub fn compute_w8_row_range_x4(
    data: &[i8],
    scales: &[f32],
    in_dim: usize,
    row0: usize,
    out_slices: [&mut [f32]; 4],
    qx: [&[i8]; 4],
    scale_x: [f32; 4],
) {
    let count = out_slices[0].len();
    let row_end = row0.saturating_add(count);
    assert!(out_slices.iter().all(|s| s.len() == count));
    assert!(qx.iter().all(|q| q.len() >= in_dim));
    assert!(scales.len() >= row_end);
    assert!(row_end.saturating_mul(in_dim) <= data.len());

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 verificado em runtime e limites validados acima.
            unsafe {
                compute_w8_row_range_x4_avx2(data, scales, in_dim, row0, out_slices, qx, scale_x);
            }
            return;
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        let [o0, o1, o2, o3] = out_slices;
        let [s0, s1, s2, s3] = scale_x;
        let qx_in = [
            &qx[0][..in_dim],
            &qx[1][..in_dim],
            &qx[2][..in_dim],
            &qx[3][..in_dim],
        ];
        for i in 0..count {
            let row = row0 + i;
            let w_row = &data[row * in_dim..(row + 1) * in_dim];
            let sw = scales[row];
            // SAFETY: NEON é padrão em aarch64 e limites foram validados acima.
            let accs = unsafe { dot_i8_x4_neon(w_row, qx_in) };
            o0[i] = (accs[0] as f32) * (sw * s0);
            o1[i] = (accs[1] as f32) * (sw * s1);
            o2[i] = (accs[2] as f32) * (sw * s2);
            o3[i] = (accs[3] as f32) * (sw * s3);
        }
        return;
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        let [o0, o1, o2, o3] = out_slices;
        let [s0, s1, s2, s3] = scale_x;
        let qx_in = [
            &qx[0][..in_dim],
            &qx[1][..in_dim],
            &qx[2][..in_dim],
            &qx[3][..in_dim],
        ];
        for i in 0..count {
            let row = row0 + i;
            let w_row = &data[row * in_dim..(row + 1) * in_dim];
            let sw = scales[row];
            let accs = dot_i8_x4_scalar(w_row, qx_in);
            o0[i] = (accs[0] as f32) * (sw * s0);
            o1[i] = (accs[1] as f32) * (sw * s1);
            o2[i] = (accs[2] as f32) * (sw * s2);
            o3[i] = (accs[3] as f32) * (sw * s3);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_epi32(v: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::{
        _mm_add_epi32, _mm_cvtsi128_si32, _mm_shuffle_epi32, _mm256_castsi256_si128,
        _mm256_extracti128_si256,
    };
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256(v, 1);
    let sum128 = _mm_add_epi32(lo, hi);
    let shuf = _mm_shuffle_epi32(sum128, 0x4E);
    let sum64 = _mm_add_epi32(sum128, shuf);
    let shuf2 = _mm_shuffle_epi32(sum64, 0x01);
    _mm_cvtsi128_si32(_mm_add_epi32(sum64, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn compute_w8_row_range_avx2(
    data: &[i8],
    scales: &[f32],
    in_dim: usize,
    row0: usize,
    out_slice: &mut [f32],
    qx: &[i8],
    scale_x: f32,
) {
    use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};

    let qx_in = &qx[..in_dim];
    let count = out_slice.len();
    for (i, dst) in out_slice.iter_mut().enumerate() {
        let row = row0 + i;
        if i + 1 < count {
            let next_start = (row + 1) * in_dim;
            // SAFETY: `next_start < data.len()` validado pelo chamador; prefetch é apenas hint.
            unsafe {
                let p = data.as_ptr().add(next_start);
                _mm_prefetch::<_MM_HINT_T0>(p);
                if in_dim >= 256 {
                    _mm_prefetch::<_MM_HINT_T0>(p.add(256));
                }
            }
        }
        let start = row * in_dim;
        // SAFETY: `#[target_feature(enable = "avx2")]` ativo e limites validados pelo chamador.
        let acc = unsafe { dot_i8_avx2(&data[start..start + in_dim], qx_in) };
        *dst = (acc as f32) * (scales[row] * scale_x);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn compute_w8_row_range_x4_avx2(
    data: &[i8],
    scales: &[f32],
    in_dim: usize,
    row0: usize,
    out_slices: [&mut [f32]; 4],
    qx: [&[i8]; 4],
    scale_x: [f32; 4],
) {
    use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};

    let [o0, o1, o2, o3] = out_slices;
    let [s0, s1, s2, s3] = scale_x;
    let qx_in = [
        &qx[0][..in_dim],
        &qx[1][..in_dim],
        &qx[2][..in_dim],
        &qx[3][..in_dim],
    ];
    let count = o0.len();

    for i in 0..count {
        let row = row0 + i;
        if i + 1 < count {
            let next_start = (row + 1) * in_dim;
            // SAFETY: `next_start < data.len()` validado pelo chamador; prefetch é apenas hint.
            unsafe {
                let p = data.as_ptr().add(next_start);
                _mm_prefetch::<_MM_HINT_T0>(p);
                if in_dim >= 256 {
                    _mm_prefetch::<_MM_HINT_T0>(p.add(256));
                }
            }
        }
        let start = row * in_dim;
        let sw = scales[row];
        // SAFETY: `#[target_feature(enable = "avx2")]` ativo e limites validados pelo chamador.
        let accs = unsafe { dot_i8_x4_avx2(&data[start..start + in_dim], qx_in) };
        o0[i] = (accs[0] as f32) * (sw * s0);
        o1[i] = (accs[1] as f32) * (sw * s1);
        o2[i] = (accs[2] as f32) * (sw * s2);
        o3[i] = (accs[3] as f32) * (sw * s3);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_avx2(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm256_add_epi32, _mm256_cvtepi8_epi16, _mm256_madd_epi16,
        _mm256_setzero_si256,
    };

    let n = a.len();
    debug_assert_eq!(n, b.len());
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut i = 0_usize;

    // SAFETY: AVX2 ativo pelo `#[target_feature]`; todos os acessos são limitados por `n`.
    unsafe {
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();

        while i + 32 <= n {
            let a0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(pa.add(i).cast::<__m128i>()));
            let b0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(pb.add(i).cast::<__m128i>()));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(a0, b0));

            let a1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(pa.add(i + 16).cast::<__m128i>()));
            let b1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(pb.add(i + 16).cast::<__m128i>()));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(a1, b1));

            i += 32;
        }

        if i + 16 <= n {
            let a0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(pa.add(i).cast::<__m128i>()));
            let b0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(pb.add(i).cast::<__m128i>()));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(a0, b0));
            i += 16;
        }

        let mut sum = hsum256_epi32(_mm256_add_epi32(acc0, acc1));
        while i < n {
            sum += i32::from(*pa.add(i)) * i32::from(*pb.add(i));
            i += 1;
        }
        sum
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_x4_avx2(w: &[i8], xs: [&[i8]; 4]) -> [i32; 4] {
    use std::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm256_add_epi32, _mm256_cvtepi8_epi16, _mm256_madd_epi16,
        _mm256_setzero_si256,
    };

    let n = w.len();
    debug_assert!(xs.iter().all(|x| x.len() >= n));
    let pw = w.as_ptr();
    let p0 = xs[0].as_ptr();
    let p1 = xs[1].as_ptr();
    let p2 = xs[2].as_ptr();
    let p3 = xs[3].as_ptr();
    let mut i = 0_usize;

    // SAFETY: AVX2 ativo pelo `#[target_feature]`; todos os acessos são limitados por `n`.
    unsafe {
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let mut acc2 = _mm256_setzero_si256();
        let mut acc3 = _mm256_setzero_si256();

        while i + 16 <= n {
            let w16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(pw.add(i).cast::<__m128i>()));

            let x0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.add(i).cast::<__m128i>()));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(w16, x0));

            let x1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(p1.add(i).cast::<__m128i>()));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(w16, x1));

            let x2 = _mm256_cvtepi8_epi16(_mm_loadu_si128(p2.add(i).cast::<__m128i>()));
            acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(w16, x2));

            let x3 = _mm256_cvtepi8_epi16(_mm_loadu_si128(p3.add(i).cast::<__m128i>()));
            acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(w16, x3));

            i += 16;
        }

        let mut sums = [
            hsum256_epi32(acc0),
            hsum256_epi32(acc1),
            hsum256_epi32(acc2),
            hsum256_epi32(acc3),
        ];

        while i < n {
            let wv = i32::from(*pw.add(i));
            sums[0] += wv * i32::from(*p0.add(i));
            sums[1] += wv * i32::from(*p1.add(i));
            sums[2] += wv * i32::from(*p2.add(i));
            sums[3] += wv * i32::from(*p3.add(i));
            i += 1;
        }

        sums
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn dot_i8_neon(a: &[i8], b: &[i8]) -> i32 {
    use core::arch::aarch64::{
        vaddvq_s32, vdupq_n_s32, vget_high_s8, vget_low_s8, vld1q_s8, vmull_s8, vpadalq_s16,
    };

    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut i = 0_usize;

    // SAFETY: NEON é baseline em aarch64 e todos os acessos são limitados por `n`.
    unsafe {
        let mut acc = vdupq_n_s32(0);
        while i + 16 <= n {
            let va = vld1q_s8(pa.add(i));
            let vb = vld1q_s8(pb.add(i));
            acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(va), vget_low_s8(vb)));
            acc = vpadalq_s16(acc, vmull_s8(vget_high_s8(va), vget_high_s8(vb)));
            i += 16;
        }
        let mut sum = vaddvq_s32(acc);
        while i < n {
            sum += i32::from(*pa.add(i)) * i32::from(*pb.add(i));
            i += 1;
        }
        sum
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn dot_i8_x4_neon(w: &[i8], xs: [&[i8]; 4]) -> [i32; 4] {
    use core::arch::aarch64::{
        vaddvq_s32, vdupq_n_s32, vget_high_s8, vget_low_s8, vld1q_s8, vmull_s8, vpadalq_s16,
    };

    let n = w.len();
    let pw = w.as_ptr();
    let p0 = xs[0].as_ptr();
    let p1 = xs[1].as_ptr();
    let p2 = xs[2].as_ptr();
    let p3 = xs[3].as_ptr();
    let mut i = 0_usize;

    // SAFETY: NEON é baseline em aarch64 e todos os acessos são limitados por `n`.
    unsafe {
        let mut acc0 = vdupq_n_s32(0);
        let mut acc1 = vdupq_n_s32(0);
        let mut acc2 = vdupq_n_s32(0);
        let mut acc3 = vdupq_n_s32(0);

        while i + 16 <= n {
            let vw = vld1q_s8(pw.add(i));
            let wl = vget_low_s8(vw);
            let wh = vget_high_s8(vw);

            let v0 = vld1q_s8(p0.add(i));
            acc0 = vpadalq_s16(acc0, vmull_s8(wl, vget_low_s8(v0)));
            acc0 = vpadalq_s16(acc0, vmull_s8(wh, vget_high_s8(v0)));

            let v1 = vld1q_s8(p1.add(i));
            acc1 = vpadalq_s16(acc1, vmull_s8(wl, vget_low_s8(v1)));
            acc1 = vpadalq_s16(acc1, vmull_s8(wh, vget_high_s8(v1)));

            let v2 = vld1q_s8(p2.add(i));
            acc2 = vpadalq_s16(acc2, vmull_s8(wl, vget_low_s8(v2)));
            acc2 = vpadalq_s16(acc2, vmull_s8(wh, vget_high_s8(v2)));

            let v3 = vld1q_s8(p3.add(i));
            acc3 = vpadalq_s16(acc3, vmull_s8(wl, vget_low_s8(v3)));
            acc3 = vpadalq_s16(acc3, vmull_s8(wh, vget_high_s8(v3)));

            i += 16;
        }

        let mut sums = [
            vaddvq_s32(acc0),
            vaddvq_s32(acc1),
            vaddvq_s32(acc2),
            vaddvq_s32(acc3),
        ];

        while i < n {
            let wv = i32::from(*pw.add(i));
            sums[0] += wv * i32::from(*p0.add(i));
            sums[1] += wv * i32::from(*p1.add(i));
            sums[2] += wv * i32::from(*p2.add(i));
            sums[3] += wv * i32::from(*p3.add(i));
            i += 1;
        }

        sums
    }
}

/// Referência escalar exata `i8 × i8 -> i32`.
#[inline]
#[must_use]
pub fn dot_i8_scalar(a: &[i8], b: &[i8]) -> i32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| i32::from(x) * i32::from(y))
        .sum()
}

/// Referência escalar exata `M × 4`.
#[inline]
#[must_use]
pub fn dot_i8_x4_scalar(w: &[i8], xs: [&[i8]; 4]) -> [i32; 4] {
    let mut sums = [0_i32; 4];
    for (i, &wv) in w.iter().enumerate() {
        let wi = i32::from(wv);
        sums[0] += wi * i32::from(xs[0][i]);
        sums[1] += wi * i32::from(xs[1][i]);
        sums[2] += wi * i32::from(xs[2][i]);
        sums[3] += wi * i32::from(xs[3][i]);
    }
    sums
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_i8_and_x4_match_scalar_bit_exact_including_i8_min() {
        for in_dim in [1_usize, 7, 15, 16, 17, 31, 32, 33, 64, 192, 768] {
            let mut w: Vec<i8> = (0..in_dim)
                .map(|i| (((i * 37 + 5) % 256) as i32 - 128) as i8)
                .collect();
            let mut x_vecs: Vec<Vec<i8>> = (0..4)
                .map(|k| {
                    (0..in_dim)
                        .map(|i| (((i * (29 + k * 7) + k * 13) % 256) as i32 - 128) as i8)
                        .collect()
                })
                .collect();
            // Força extremos (-128 * -128) na primeira posição
            w[0] = i8::MIN;
            x_vecs[0][0] = i8::MIN;
            x_vecs[1][0] = i8::MAX;

            let xs = [
                &x_vecs[0][..],
                &x_vecs[1][..],
                &x_vecs[2][..],
                &x_vecs[3][..],
            ];
            for k in 0..4 {
                assert_eq!(
                    dot_i8(&w, xs[k]),
                    dot_i8_scalar(&w, xs[k]),
                    "in_dim={in_dim} k={k}"
                );
            }
            assert_eq!(
                dot_i8_x4(&w, xs),
                dot_i8_x4_scalar(&w, xs),
                "x4 in_dim={in_dim}"
            );
        }
    }

    #[test]
    fn compute_w8_row_range_and_x4_match_scalar() {
        let rows = 11;
        let in_dim = 768;
        let data: Vec<i8> = (0..rows * in_dim)
            .map(|i| (((i * 17 + 3) % 255) as i32 - 127) as i8)
            .collect();
        let scales: Vec<f32> = (0..rows).map(|r| 0.01 + r as f32 * 0.002).collect();
        let qxs: Vec<Vec<i8>> = (0..4)
            .map(|k| {
                (0..in_dim)
                    .map(|i| (((i * (13 + k * 5) + k * 9) % 255) as i32 - 127) as i8)
                    .collect()
            })
            .collect();
        let s_in = [0.02_f32, 0.03, 0.015, 0.025];
        let qx_refs = [&qxs[0][..], &qxs[1][..], &qxs[2][..], &qxs[3][..]];

        let mut single_out = vec![0.0_f32; rows];
        compute_w8_row_range(
            &data,
            &scales,
            in_dim,
            0,
            &mut single_out,
            qx_refs[0],
            s_in[0],
        );

        let mut o0 = vec![0.0_f32; rows];
        let mut o1 = vec![0.0_f32; rows];
        let mut o2 = vec![0.0_f32; rows];
        let mut o3 = vec![0.0_f32; rows];
        compute_w8_row_range_x4(
            &data,
            &scales,
            in_dim,
            0,
            [&mut o0, &mut o1, &mut o2, &mut o3],
            qx_refs,
            s_in,
        );

        for r in 0..rows {
            let w_row = &data[r * in_dim..(r + 1) * in_dim];
            let exp0 = (dot_i8_scalar(w_row, qx_refs[0]) as f32) * (scales[r] * s_in[0]);
            assert_eq!(single_out[r], exp0);
            assert_eq!(o0[r], exp0);
            assert_eq!(
                o1[r],
                (dot_i8_scalar(w_row, qx_refs[1]) as f32) * (scales[r] * s_in[1])
            );
            assert_eq!(
                o2[r],
                (dot_i8_scalar(w_row, qx_refs[2]) as f32) * (scales[r] * s_in[2])
            );
            assert_eq!(
                o3[r],
                (dot_i8_scalar(w_row, qx_refs[3]) as f32) * (scales[r] * s_in[3])
            );
        }
    }
}
