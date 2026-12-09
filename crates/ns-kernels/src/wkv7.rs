//! Kernels SIMD para a recorrência matricial RWKV-7 (Regra Delta Generalizada)
//! e cálculo vetorizado do decaimento `w = exp(-e^{-0.5} * sigmoid(w_logit))`.

/// Constante oficial RWKV-7: `-e^{-0.5}`.
pub const NEG_EXP_NEG_HALF: f32 = -0.606_530_66;

/// Calcula `w_decay[j] = exp(-e^{-0.5} * sigmoid(w_logit[j]))` usando AVX2+FMA quando disponível.
pub fn wkv7_decay_from_logits(w_logit: &[f32], w_decay_out: &mut [f32]) {
    assert_eq!(w_logit.len(), w_decay_out.len());

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 e FMA verificados em runtime e comprimentos iguais validados acima.
            unsafe {
                wkv7_decay_from_logits_avx2(w_logit, w_decay_out);
            }
            return;
        }
    }

    wkv7_decay_from_logits_scalar(w_logit, w_decay_out);
}

/// Referência escalar de [`wkv7_decay_from_logits`].
#[inline]
pub fn wkv7_decay_from_logits_scalar(w_logit: &[f32], w_decay_out: &mut [f32]) {
    for (dst, &wl) in w_decay_out.iter_mut().zip(w_logit.iter()) {
        let sig = 1.0 / (1.0 + (-wl).exp());
        *dst = (NEG_EXP_NEG_HALF * sig).exp();
    }
}

/// Executa 1 passo da Regra Delta Generalizada do RWKV-7 em um head `hd × hd`:
/// - `ak[j] = a[j] * kk[j]`
/// - Para cada linha `i` de `s_mat`:
///   - `sa = dot(S[i, :], kk)`
///   - `S'[i, j] = S[i, j] * w_decay[j] - sa * ak[j] + v[i] * k_hat[j]`
///   - `y_out[i] = dot(S'[i, :], r)`
///
/// No caminho rápido AVX2+FMA com `hd == 64`, cada linha da matriz `S` é carregada **1 única vez**
/// em 8 registradores YMM (fundindo `dot(kk)`, atualização de estado e `dot(r)`).
#[allow(clippy::too_many_arguments)]
pub fn wkv7_head_step(
    s_mat: &mut [f32],
    r: &[f32],
    w_decay: &[f32],
    k_hat: &[f32],
    v: &[f32],
    kk: &[f32],
    a: &[f32],
    ak_scratch: &mut [f32],
    y_out: &mut [f32],
) {
    let hd = r.len();
    assert_eq!(s_mat.len(), hd * hd);
    assert_eq!(w_decay.len(), hd);
    assert_eq!(k_hat.len(), hd);
    assert_eq!(v.len(), hd);
    assert_eq!(kk.len(), hd);
    assert_eq!(a.len(), hd);
    assert_eq!(ak_scratch.len(), hd);
    assert_eq!(y_out.len(), hd);

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 e FMA verificados em runtime e dimensões validadas acima.
            unsafe {
                if hd == 64 {
                    wkv7_head_step_hd64_avx2(s_mat, r, w_decay, k_hat, v, kk, a, ak_scratch, y_out);
                } else {
                    wkv7_head_step_generic_avx2(
                        s_mat, r, w_decay, k_hat, v, kk, a, ak_scratch, y_out,
                    );
                }
            }
            return;
        }
    }

    wkv7_head_step_scalar(s_mat, r, w_decay, k_hat, v, kk, a, ak_scratch, y_out);
}

/// Referência escalar de [`wkv7_head_step`].
#[allow(clippy::too_many_arguments)]
pub fn wkv7_head_step_scalar(
    s_mat: &mut [f32],
    r: &[f32],
    w_decay: &[f32],
    k_hat: &[f32],
    v: &[f32],
    kk: &[f32],
    a: &[f32],
    ak_scratch: &mut [f32],
    y_out: &mut [f32],
) {
    let hd = r.len();
    for j in 0..hd {
        ak_scratch[j] = a[j] * kk[j];
    }

    for i in 0..hd {
        let row = &mut s_mat[i * hd..(i + 1) * hd];
        let mut sa = 0.0_f32;
        for j in 0..hd {
            sa = row[j].mul_add(kk[j], sa);
        }
        let neg_sa = -sa;
        let vi = v[i];
        let mut yi = 0.0_f32;
        for j in 0..hd {
            let updated = vi.mul_add(k_hat[j], neg_sa.mul_add(ak_scratch[j], row[j] * w_decay[j]));
            row[j] = updated;
            yi = updated.mul_add(r[j], yi);
        }
        y_out[i] = yi;
    }
}

/// `exp(x)` vetorizado AVX2+FMA com redução Cody-Waite + polinômio grau 6 (erro relativo `< 2e-7`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn fast_exp_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::{
        _MM_FROUND_NO_EXC, _MM_FROUND_TO_NEAREST_INT, _mm256_add_epi32, _mm256_castsi256_ps,
        _mm256_cvtps_epi32, _mm256_fmadd_ps, _mm256_fnmadd_ps, _mm256_max_ps, _mm256_min_ps,
        _mm256_mul_ps, _mm256_round_ps, _mm256_set1_epi32, _mm256_set1_ps, _mm256_slli_epi32,
    };

    let xc = _mm256_max_ps(
        _mm256_min_ps(x, _mm256_set1_ps(88.0)),
        _mm256_set1_ps(-87.3),
    );
    let n = _mm256_round_ps(
        _mm256_mul_ps(xc, _mm256_set1_ps(std::f32::consts::LOG2_E)),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
    );

    // Redução Cody-Waite: r = xc - n * LN2_HI - n * LN2_LO, |r| <= ln(2)/2
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693_359_375), xc);
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.121_944_4e-4), r);

    let mut p = _mm256_set1_ps(1.0 / 720.0);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 120.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 24.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 6.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));

    let ni = _mm256_cvtps_epi32(n);
    let pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_add_epi32(ni, _mm256_set1_epi32(127)),
        23,
    ));
    _mm256_mul_ps(p, pow2n)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn wkv7_decay_from_logits_avx2(w_logit: &[f32], w_decay_out: &mut [f32]) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_div_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps,
        _mm256_storeu_ps, _mm256_sub_ps,
    };

    let n = w_logit.len();
    let pin = w_logit.as_ptr();
    let pout = w_decay_out.as_mut_ptr();
    let mut i = 0_usize;

    // SAFETY: AVX2+FMA ativos pelo `#[target_feature]`; acessos limitados por `n`.
    unsafe {
        let zero = _mm256_set1_ps(0.0);
        let one = _mm256_set1_ps(1.0);
        let c_neg = _mm256_set1_ps(NEG_EXP_NEG_HALF);

        while i + 8 <= n {
            let wl = _mm256_loadu_ps(pin.add(i));
            let neg_wl = _mm256_sub_ps(zero, wl);
            let sig = _mm256_div_ps(one, _mm256_add_ps(one, fast_exp_avx2(neg_wl)));
            let decay = fast_exp_avx2(_mm256_mul_ps(c_neg, sig));
            _mm256_storeu_ps(pout.add(i), decay);
            i += 8;
        }
    }

    while i < n {
        let sig = 1.0 / (1.0 + (-w_logit[i]).exp());
        w_decay_out[i] = (NEG_EXP_NEG_HALF * sig).exp();
        i += 1;
    }
}

/// Caminho rápido especializado para `hd == 64`: mantém toda a linha `S[i, 0..64]` em 8 YMM.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn wkv7_head_step_hd64_avx2(
    s_mat: &mut [f32],
    r: &[f32],
    w_decay: &[f32],
    k_hat: &[f32],
    v: &[f32],
    kk: &[f32],
    a: &[f32],
    ak_scratch: &mut [f32],
    y_out: &mut [f32],
) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps,
        _mm256_setzero_ps, _mm256_storeu_ps,
    };

    let ps = s_mat.as_mut_ptr();
    let pr = r.as_ptr();
    let pw = w_decay.as_ptr();
    let pkhat = k_hat.as_ptr();
    let pv = v.as_ptr();
    let pkk = kk.as_ptr();
    let pa = a.as_ptr();
    let pak = ak_scratch.as_mut_ptr();
    let py = y_out.as_mut_ptr();

    // SAFETY: AVX2+FMA ativos pelo `#[target_feature]`; `hd == 64` e buffers validados pelo chamador.
    unsafe {
        let mut g = 0_usize;
        while g < 64 {
            let va = _mm256_loadu_ps(pa.add(g));
            let vkk = _mm256_loadu_ps(pkk.add(g));
            _mm256_storeu_ps(pak.add(g), _mm256_mul_ps(va, vkk));
            g += 8;
        }

        for i in 0..64 {
            let row_ptr = ps.add(i * 64);

            // 1 única leitura da linha inteira de 64 floats em 8 registradores YMM
            let s0 = _mm256_loadu_ps(row_ptr);
            let s1 = _mm256_loadu_ps(row_ptr.add(8));
            let s2 = _mm256_loadu_ps(row_ptr.add(16));
            let s3 = _mm256_loadu_ps(row_ptr.add(24));
            let s4 = _mm256_loadu_ps(row_ptr.add(32));
            let s5 = _mm256_loadu_ps(row_ptr.add(40));
            let s6 = _mm256_loadu_ps(row_ptr.add(48));
            let s7 = _mm256_loadu_ps(row_ptr.add(56));

            let mut sa0 = _mm256_mul_ps(s0, _mm256_loadu_ps(pkk));
            let mut sa1 = _mm256_mul_ps(s1, _mm256_loadu_ps(pkk.add(8)));
            sa0 = _mm256_fmadd_ps(s2, _mm256_loadu_ps(pkk.add(16)), sa0);
            sa1 = _mm256_fmadd_ps(s3, _mm256_loadu_ps(pkk.add(24)), sa1);
            sa0 = _mm256_fmadd_ps(s4, _mm256_loadu_ps(pkk.add(32)), sa0);
            sa1 = _mm256_fmadd_ps(s5, _mm256_loadu_ps(pkk.add(40)), sa1);
            sa0 = _mm256_fmadd_ps(s6, _mm256_loadu_ps(pkk.add(48)), sa0);
            sa1 = _mm256_fmadd_ps(s7, _mm256_loadu_ps(pkk.add(56)), sa1);

            let neg_sa_v = _mm256_set1_ps(-crate::hsum256_ps(_mm256_add_ps(sa0, sa1)));
            let vi_v = _mm256_set1_ps(*pv.add(i));

            let mut y0 = _mm256_setzero_ps();
            let mut y1 = _mm256_setzero_ps();

            macro_rules! update_lane {
                ($s:expr, $off:expr, $yacc:expr) => {{
                    let updated = _mm256_fmadd_ps(
                        vi_v,
                        _mm256_loadu_ps(pkhat.add($off)),
                        _mm256_fmadd_ps(
                            neg_sa_v,
                            _mm256_loadu_ps(pak.add($off)),
                            _mm256_mul_ps($s, _mm256_loadu_ps(pw.add($off))),
                        ),
                    );
                    _mm256_storeu_ps(row_ptr.add($off), updated);
                    $yacc = _mm256_fmadd_ps(updated, _mm256_loadu_ps(pr.add($off)), $yacc);
                }};
            }

            update_lane!(s0, 0, y0);
            update_lane!(s1, 8, y1);
            update_lane!(s2, 16, y0);
            update_lane!(s3, 24, y1);
            update_lane!(s4, 32, y0);
            update_lane!(s5, 40, y1);
            update_lane!(s6, 48, y0);
            update_lane!(s7, 56, y1);

            *py.add(i) = crate::hsum256_ps(_mm256_add_ps(y0, y1));
        }
    }
}

/// Caminho AVX2+FMA genérico para `hd != 64`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn wkv7_head_step_generic_avx2(
    s_mat: &mut [f32],
    r: &[f32],
    w_decay: &[f32],
    k_hat: &[f32],
    v: &[f32],
    kk: &[f32],
    a: &[f32],
    ak_scratch: &mut [f32],
    y_out: &mut [f32],
) {
    use std::arch::x86_64::{
        _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_setzero_ps,
        _mm256_storeu_ps,
    };

    let hd = r.len();
    let ps = s_mat.as_mut_ptr();
    let pr = r.as_ptr();
    let pw = w_decay.as_ptr();
    let pkhat = k_hat.as_ptr();
    let pv = v.as_ptr();
    let pkk = kk.as_ptr();
    let pa = a.as_ptr();
    let pak = ak_scratch.as_mut_ptr();
    let py = y_out.as_mut_ptr();

    // SAFETY: AVX2+FMA ativos pelo `#[target_feature]`; dimensões validadas pelo chamador.
    unsafe {
        let mut j = 0_usize;
        while j + 8 <= hd {
            let va = _mm256_loadu_ps(pa.add(j));
            let vkk = _mm256_loadu_ps(pkk.add(j));
            _mm256_storeu_ps(pak.add(j), _mm256_mul_ps(va, vkk));
            j += 8;
        }
        while j < hd {
            *pak.add(j) = *pa.add(j) * *pkk.add(j);
            j += 1;
        }

        for i in 0..hd {
            let row_ptr = ps.add(i * hd);

            let mut sa_v = _mm256_setzero_ps();
            let mut j = 0_usize;
            while j + 8 <= hd {
                sa_v = _mm256_fmadd_ps(
                    _mm256_loadu_ps(row_ptr.add(j)),
                    _mm256_loadu_ps(pkk.add(j)),
                    sa_v,
                );
                j += 8;
            }
            let mut sa = crate::hsum256_ps(sa_v);
            while j < hd {
                sa = (*row_ptr.add(j)).mul_add(*pkk.add(j), sa);
                j += 1;
            }

            let neg_sa = -sa;
            let vi = *pv.add(i);
            let neg_sa_v = _mm256_set1_ps(neg_sa);
            let vi_v = _mm256_set1_ps(vi);

            let mut y_v = _mm256_setzero_ps();
            let mut j = 0_usize;
            while j + 8 <= hd {
                let s = _mm256_loadu_ps(row_ptr.add(j));
                let updated = _mm256_fmadd_ps(
                    vi_v,
                    _mm256_loadu_ps(pkhat.add(j)),
                    _mm256_fmadd_ps(
                        neg_sa_v,
                        _mm256_loadu_ps(pak.add(j)),
                        _mm256_mul_ps(s, _mm256_loadu_ps(pw.add(j))),
                    ),
                );
                _mm256_storeu_ps(row_ptr.add(j), updated);
                y_v = _mm256_fmadd_ps(updated, _mm256_loadu_ps(pr.add(j)), y_v);
                j += 8;
            }
            let mut yi = crate::hsum256_ps(y_v);
            while j < hd {
                let updated = vi.mul_add(
                    *pkhat.add(j),
                    neg_sa.mul_add(*pak.add(j), *row_ptr.add(j) * *pw.add(j)),
                );
                *row_ptr.add(j) = updated;
                yi = updated.mul_add(*pr.add(j), yi);
                j += 1;
            }
            *py.add(i) = yi;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decay_from_logits_matches_scalar_within_1e6() {
        let logits: Vec<f32> = (-128..128).map(|i| (i as f32) * 0.25).collect();
        let mut got = vec![0.0_f32; logits.len()];
        let mut exp = vec![0.0_f32; logits.len()];

        wkv7_decay_from_logits(&logits, &mut got);
        wkv7_decay_from_logits_scalar(&logits, &mut exp);

        for (i, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
            assert!(
                (g - e).abs() < 1e-6,
                "idx={i} logit={} got={g} exp={e}",
                logits[i]
            );
        }
    }

    #[test]
    fn wkv7_head_step_matches_scalar_for_hd64_and_generic_dims() {
        for hd in [12_usize, 16, 32, 64, 72] {
            let mut s_simd: Vec<f32> = (0..hd * hd)
                .map(|i| (((i * 19 + 7) % 97) as f32 - 48.0) * 0.01)
                .collect();
            let mut s_ref = s_simd.clone();

            let r: Vec<f32> = (0..hd).map(|i| ((i as f32) * 0.13).sin()).collect();
            let w: Vec<f32> = (0..hd)
                .map(|i| 0.55 + 0.4 * ((i as f32) * 0.07).cos().abs())
                .collect();
            let k_hat: Vec<f32> = (0..hd).map(|i| ((i as f32) * 0.17).cos() * 0.5).collect();
            let v: Vec<f32> = (0..hd).map(|i| ((i as f32) * 0.23).sin() * 0.8).collect();
            let kk: Vec<f32> = (0..hd).map(|i| ((i as f32) * 0.11).sin() * 0.12).collect();
            let a: Vec<f32> = (0..hd)
                .map(|i| 0.1 + 0.8 * ((i as f32) * 0.09).sin().abs())
                .collect();

            let mut ak_simd = vec![0.0_f32; hd];
            let mut ak_ref = vec![0.0_f32; hd];
            let mut y_simd = vec![0.0_f32; hd];
            let mut y_ref = vec![0.0_f32; hd];

            wkv7_head_step(
                &mut s_simd,
                &r,
                &w,
                &k_hat,
                &v,
                &kk,
                &a,
                &mut ak_simd,
                &mut y_simd,
            );
            wkv7_head_step_scalar(
                &mut s_ref,
                &r,
                &w,
                &k_hat,
                &v,
                &kk,
                &a,
                &mut ak_ref,
                &mut y_ref,
            );

            for (i, (&g, &e)) in y_simd.iter().zip(y_ref.iter()).enumerate() {
                assert!((g - e).abs() < 1e-5, "hd={hd} y[{i}]: got={g} vs exp={e}");
            }
            for (i, (&g, &e)) in s_simd.iter().zip(s_ref.iter()).enumerate() {
                assert!((g - e).abs() < 1e-5, "hd={hd} s[{i}]: got={g} vs exp={e}");
            }
        }
    }
}
