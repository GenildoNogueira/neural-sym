use safetensors::SafeTensors;

use crate::error::LlmError;
use crate::quant::{QuantFormat, QuantizedMatrix};

/// Preditor de baixo posto ASVD (`W_key ≈ U_r * V_r`) para leitura esparsa top-k de `cm.key`.
///
/// Orçamento no RWKV-7 1.5B (`r = 64`, 24 camadas):
/// - `v_proj` (`[64, 2048]` em `W8`): `128,2 KiB`/camada
/// - `u_proj` (`[8192, 64]` em `Q4`): `288,0 KiB`/camada
/// - Total 24 camadas: `9,76 MiB` (cabe na L3 junto com o estado `F32` de `12,4 MiB`).
#[derive(Debug, Clone)]
pub struct AsvdKeyPredictor {
    rank: usize,
    top_k: usize,
    v_proj: QuantizedMatrix,
    u_proj: QuantizedMatrix,
}

/// Buffers reutilizáveis por `Rwkv7State` (zero alocação no decode).
/// Os `scores` reutilizam `Rwkv7Scratch::cm_k`; apenas `scores_work` (`32 KiB` no 1.5B) é adicional.
#[derive(Debug, Clone)]
pub struct AsvdKeyScratch {
    z: Box<[f32]>,
    q_z: Box<[i8]>,
}

impl AsvdKeyScratch {
    #[must_use]
    pub fn new(rank: usize, _ffn_dim: usize) -> Self {
        Self {
            z: vec![0.0_f32; rank.max(1)].into_boxed_slice(),
            q_z: vec![0_i8; rank.max(1)].into_boxed_slice(),
        }
    }
}

fn env_asvd_disabled() -> bool {
    matches!(
        std::env::var("NS_FFN_ASVD_DISABLE")
            .ok()
            .as_deref()
            .map(str::trim),
        Some("1" | "true" | "TRUE" | "yes")
    )
}

fn env_asvd_top_k_override() -> Option<usize> {
    std::env::var("NS_FFN_ASVD_TOP_K")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
}

impl AsvdKeyPredictor {
    /// Constrói um preditor em memória a partir de fatores `f32` (`V_r [rank, d]`, `U_r [ffn, rank]`).
    ///
    /// # Errors
    ///
    /// Retorna [`LlmError::ModelLoad`] se as dimensões forem inválidas.
    pub fn from_f32(
        v_weights: &[f32],
        u_weights: &[f32],
        d_model: usize,
        ffn_dim: usize,
        rank: usize,
        top_k: usize,
        u_format: QuantFormat,
    ) -> Result<Self, LlmError> {
        let v_proj =
            QuantizedMatrix::from_f32_with_format(v_weights, rank, d_model, QuantFormat::W8)?;
        let u_proj = QuantizedMatrix::from_f32_with_format(u_weights, ffn_dim, rank, u_format)?;
        Ok(Self {
            rank,
            top_k: top_k.clamp(1, ffn_dim),
            v_proj,
            u_proj,
        })
    }

    /// Carrega `prefix.key_asvd_{v,u}.weight` do `.safetensors` se existirem.
    /// Retorna `Ok(None)` quando desativado (`NS_FFN_ASVD_DISABLE=1`), `rank == 0`,
    /// `top_k >= ffn_dim` ou quando a camada foi exportada sem preditor (ex.: `L00` densa).
    ///
    /// # Errors
    ///
    /// Retorna [`LlmError::ModelLoad`] se apenas um tensor existir ou se o shape/dtype for inválido.
    pub fn load_optional(
        st: &SafeTensors<'_>,
        prefix: &str,
        d_model: usize,
        ffn_dim: usize,
        rank: usize,
        default_top_k: usize,
        u_format: QuantFormat,
    ) -> Result<Option<Self>, LlmError> {
        if env_asvd_disabled() || rank == 0 {
            return Ok(None);
        }

        let top_k = env_asvd_top_k_override().unwrap_or(default_top_k);
        if top_k == 0 || top_k >= ffn_dim {
            return Ok(None);
        }

        let v_name = format!("{prefix}.key_asvd_v.weight");
        let u_name = format!("{prefix}.key_asvd_u.weight");
        let has_v = st.tensor(&v_name).is_ok() || st.tensor(&format!("{v_name}.q")).is_ok();
        let has_u = st.tensor(&u_name).is_ok() || st.tensor(&format!("{u_name}.q")).is_ok();

        if !has_v && !has_u {
            return Ok(None);
        }

        let v_proj = QuantizedMatrix::load_from_safetensors_with_format(
            st,
            &v_name,
            rank,
            d_model,
            QuantFormat::W8,
        )?;
        let u_proj = QuantizedMatrix::load_from_safetensors_with_format(
            st, &u_name, ffn_dim, rank, u_format,
        )?;

        Ok(Some(Self {
            rank,
            top_k,
            v_proj,
            u_proj,
        }))
    }

    /// Calcula os scores aproximados em `scores_out` e devolve o limiar `tau`
    /// tal que ao menos `top_k` linhas tenham `scores_out[i] >= tau`.
    #[must_use]
    pub fn predict_threshold(
        &self,
        x_shift: &[f32],
        q_x_scratch: &mut [i8],
        scratch: &mut AsvdKeyScratch,
        scores_out: &mut [f32],
    ) -> f32 {
        let r = self.rank;
        self.v_proj
            .matvec_serial_into(x_shift, q_x_scratch, &mut scratch.z[..r]);
        self.u_proj
            .matvec_into(&scratch.z[..r], &mut scratch.q_z[..r], scores_out);

        histogram_threshold_top_k(scores_out, self.top_k)
    }

    #[must_use]
    pub const fn rank(&self) -> usize {
        self.rank
    }

    #[must_use]
    pub const fn top_k(&self) -> usize {
        self.top_k
    }

    #[must_use]
    pub fn weight_bytes(&self) -> usize {
        self.v_proj.weight_bytes() + self.u_proj.weight_bytes()
    }

    pub fn write_to_nsq4<'a>(&'a self, prefix: &str, writer: &mut crate::nsq4::Nsq4Writer<'a>) {
        self.v_proj
            .write_to_nsq4(&format!("{prefix}.key_asvd_v.weight"), writer);
        self.u_proj
            .write_to_nsq4(&format!("{prefix}.key_asvd_u.weight"), writer);
    }

    /// Carrega os fatores ASVD de um arquivo `.nsq4` respeitando `NS_FFN_ASVD_DISABLE` / `NS_FFN_ASVD_TOP_K`.
    ///
    /// # Errors
    /// Retorna [`LlmError::ModelLoad`] se apenas um dos tensores existir ou tiver shape inválido.
    pub fn load_from_nsq4(
        archive: &crate::nsq4::Nsq4Archive,
        prefix: &str,
        d_model: usize,
        ffn_dim: usize,
        rank: usize,
        default_top_k: usize,
    ) -> Result<Option<Self>, LlmError> {
        if env_asvd_disabled() || rank == 0 {
            return Ok(None);
        }
        let top_k = env_asvd_top_k_override().unwrap_or(default_top_k);
        if top_k == 0 || top_k >= ffn_dim {
            return Ok(None);
        }
        let v_name = format!("{prefix}.key_asvd_v.weight");
        let u_name = format!("{prefix}.key_asvd_u.weight");
        if !archive.has_tensor(&v_name) && !archive.has_tensor(&u_name) {
            return Ok(None);
        }
        let v_proj = QuantizedMatrix::load_from_nsq4(archive, &v_name, rank, d_model)?;
        let u_proj = QuantizedMatrix::load_from_nsq4(archive, &u_name, ffn_dim, rank)?;
        Ok(Some(Self {
            rank,
            top_k,
            v_proj,
            u_proj,
        }))
    }
}

/// Encontra o limiar `tau` em O(N) via histograma de 256 bins na stack (`1 KiB` na L1d),
/// eliminando cópia de `scores` e `select_nth_unstable_by` e garantindo `kept >= top_k`.
#[inline]
fn histogram_threshold_top_k(scores: &[f32], top_k: usize) -> f32 {
    const BINS: usize = 256;
    if scores.is_empty() || top_k >= scores.len() {
        return f32::NEG_INFINITY;
    }

    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for &v in scores {
        if v < lo {
            lo = v;
        }
        if v > hi {
            hi = v;
        }
    }
    if !lo.is_finite() || !hi.is_finite() || hi <= lo {
        return lo;
    }

    let range = hi - lo;
    let inv_range = ((BINS - 1) as f32) / range;
    let mut counts = [0_u32; BINS];
    for &v in scores {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let b = (((v - lo) * inv_range) as usize).min(BINS - 1);
        counts[b] += 1;
    }

    let target = top_k as u32;
    let mut acc = 0_u32;
    let mut chosen = 0_usize;
    for b in (0..BINS).rev() {
        acc += counts[b];
        if acc >= target {
            chosen = b;
            break;
        }
    }

    // Borda inferior do bin `chosen` com pequena folga de arredondamento f32 garante `kept >= top_k`.
    lo + (chosen as f32) / inv_range - 1e-6 * range
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selected_fused_matches_dense_when_threshold_keeps_all_rows() {
        let d = 128;
        let ffn = 512;
        let w: Vec<f32> = (0..ffn * d)
            .map(|i| (((i * 2_654_435_761) >> 12) as f32).sin() * 0.5)
            .collect();
        let x: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.13).cos()).collect();
        let mat = QuantizedMatrix::from_f32_q4(&w, ffn, d).expect("q4 matrix");

        let mut q_buf = vec![0_i8; d];
        let mut dense_out = vec![0.0_f32; ffn];
        mat.matvec_into(&x, &mut q_buf, &mut dense_out);

        let scores = vec![1.0_f32; ffn];
        let mut partials: Vec<Box<[f32]>> = (0..2)
            .map(|_| vec![0.0_f32; ffn].into_boxed_slice())
            .collect();
        let (used, read_rows) = mat.matvec_selected_fused_chunks(
            &x,
            &mut q_buf,
            &scores,
            0.0,
            256,
            &mut partials,
            |cols, pre_acts, partial| {
                partial.fill(0.0);
                for (&col, &val) in cols.iter().zip(pre_acts.iter()) {
                    partial[col] = val;
                }
            },
        );
        assert_eq!(used, 2);
        assert_eq!(read_rows, ffn);

        for r in 0..ffn {
            let sparse_val = partials[0][r] + partials[1][r];
            assert!(
                (sparse_val - dense_out[r]).abs() < 1e-5,
                "row {r}: sparse={sparse_val} dense={}",
                dense_out[r]
            );
        }
    }

    #[test]
    fn predict_threshold_selects_at_least_top_k_rows() {
        let d = 128;
        let ffn = 512;
        let r = 64;
        let top_k = 128;
        let v: Vec<f32> = (0..r * d)
            .map(|i| ((i as f32) * 0.07).sin() * 0.2)
            .collect();
        let u: Vec<f32> = (0..ffn * r)
            .map(|i| ((i as f32) * 0.11).cos() * 0.3)
            .collect();
        let x: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.19).sin()).collect();

        let pred =
            AsvdKeyPredictor::from_f32(&v, &u, d, ffn, r, top_k, QuantFormat::Q4).expect("pred");
        let mut scratch = AsvdKeyScratch::new(r, ffn);
        let mut q_x = vec![0_i8; d];
        let mut scores = vec![0.0_f32; ffn];

        let tau = pred.predict_threshold(&x, &mut q_x, &mut scratch, &mut scores);
        let kept = scores.iter().filter(|&&s| s >= tau).count();
        assert!(kept >= top_k, "kept={kept} < top_k={top_k}");
    }
}
