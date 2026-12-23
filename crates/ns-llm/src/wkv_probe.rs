//! Sonda em ponto fixo para espelhar uma célula `(layer, head)` do WKV-7.
//!
//! Mantém uma cópia inteira da matriz `S` executando os mesmos 4 estágios de
//! `ns_kernels::wkv7::wkv7_head_step_scalar`, pronta para ser substituída por
//! um backend Verilator ou FPGA física via [`WkvHardwareProbe`].

/// Formato numérico em ponto fixo usado pela célula simulada.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum FixedFormat {
    /// `i16` em `[-8.0, +7.9998]`, passo `1 / 4096`.
    #[default]
    Q4f12,
    /// `i16` em `[-128.0, +127.9961]`, passo `1 / 256`.
    Q8f8,
    /// `i16` em `[-2.0, +1.9999]`, passo `1 / 16384`.
    Q2f14,
    /// `i8` em `[-8.0, +7.9375]`, passo `1 / 16`.
    Q4f4,
}

impl FixedFormat {
    pub const ALL: [Self; 4] = [Self::Q4f12, Self::Q8f8, Self::Q2f14, Self::Q4f4];

    #[must_use]
    pub const fn button_id(self) -> &'static str {
        match self {
            Self::Q4f12 => "probe-fmt-q4f12",
            Self::Q8f8 => "probe-fmt-q8f8",
            Self::Q2f14 => "probe-fmt-q2f14",
            Self::Q4f4 => "probe-fmt-q4f4",
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Q4f12 => "Q4.12",
            Self::Q8f8 => "Q8.8",
            Self::Q2f14 => "Q2.14",
            Self::Q4f4 => "Q4.4",
        }
    }

    #[must_use]
    pub const fn bit_width(self) -> u8 {
        match self {
            Self::Q4f4 => 8,
            Self::Q4f12 | Self::Q8f8 | Self::Q2f14 => 16,
        }
    }

    #[must_use]
    pub const fn frac_bits(self) -> u32 {
        match self {
            Self::Q4f12 => 12,
            Self::Q8f8 => 8,
            Self::Q2f14 => 14,
            Self::Q4f4 => 4,
        }
    }

    #[must_use]
    pub const fn reg_bounds(self) -> (i64, i64) {
        match self {
            Self::Q4f4 => (-128, 127),
            Self::Q4f12 | Self::Q8f8 | Self::Q2f14 => (-32_768, 32_767),
        }
    }

    #[must_use]
    pub const fn to_code(self) -> u32 {
        match self {
            Self::Q4f12 => 0,
            Self::Q8f8 => 1,
            Self::Q2f14 => 2,
            Self::Q4f4 => 3,
        }
    }

    #[must_use]
    pub const fn from_code(code: u32) -> Self {
        match code & 0x3 {
            1 => Self::Q8f8,
            2 => Self::Q2f14,
            3 => Self::Q4f4,
            _ => Self::Q4f12,
        }
    }

    #[inline]
    fn scale_f64(self) -> f64 {
        f64::from(1_u32 << self.frac_bits())
    }
}

/// Configuração lock-free empacotável em `AtomicU32`:
/// bit 0 = enabled, bits 1..=2 = format, bits 3..=10 = layer,
/// bits 11..=18 = head, bits 19..=31 = reset_gen.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct ProbeControl {
    enabled: bool,
    format: FixedFormat,
    layer_ix: usize,
    head_ix: usize,
    reset_gen: u16,
}

impl ProbeControl {
    const RESET_MASK: u16 = 0x1FFF;

    #[must_use]
    pub const fn new(
        enabled: bool,
        format: FixedFormat,
        layer_ix: usize,
        head_ix: usize,
        reset_gen: u16,
    ) -> Self {
        Self {
            enabled,
            format,
            layer_ix,
            head_ix,
            reset_gen: reset_gen & Self::RESET_MASK,
        }
    }

    #[must_use]
    pub const fn is_enabled(self) -> bool {
        self.enabled
    }

    #[must_use]
    pub const fn format(self) -> FixedFormat {
        self.format
    }

    #[must_use]
    pub const fn layer_ix(self) -> usize {
        self.layer_ix
    }

    #[must_use]
    pub const fn head_ix(self) -> usize {
        self.head_ix
    }

    #[must_use]
    pub const fn reset_gen(self) -> u16 {
        self.reset_gen
    }

    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    #[must_use]
    pub const fn with_format(mut self, format: FixedFormat) -> Self {
        self.format = format;
        self
    }

    #[must_use]
    pub const fn with_target(mut self, layer_ix: usize, head_ix: usize) -> Self {
        self.layer_ix = layer_ix;
        self.head_ix = head_ix;
        self
    }

    #[must_use]
    pub const fn bump_reset_gen(mut self) -> Self {
        self.reset_gen = self.reset_gen.wrapping_add(1) & Self::RESET_MASK;
        self
    }

    #[must_use]
    pub fn pack(self) -> u32 {
        let enabled = u32::from(self.enabled);
        let fmt = self.format.to_code() << 1;
        let layer = u32::try_from(self.layer_ix.min(255)).unwrap_or(255) << 3;
        let head = u32::try_from(self.head_ix.min(255)).unwrap_or(255) << 11;
        let reset_bits = u32::from(self.reset_gen & Self::RESET_MASK) << 19;
        enabled | fmt | layer | head | reset_bits
    }

    #[must_use]
    pub fn unpack(bits: u32) -> Self {
        Self {
            enabled: (bits & 0x1) != 0,
            format: FixedFormat::from_code((bits >> 1) & 0x3),
            layer_ix: usize::try_from((bits >> 3) & 0xFF).unwrap_or(0),
            head_ix: usize::try_from((bits >> 11) & 0xFF).unwrap_or(0),
            reset_gen: u16::try_from((bits >> 19) & u32::from(Self::RESET_MASK)).unwrap_or(0),
        }
    }
}

/// Vetores de entrada/saída de uma única cabeça em um passo `t`.
#[derive(Clone, Debug)]
pub struct WkvProbeTap<'a> {
    pub layer_ix: usize,
    pub head_ix: usize,
    pub r: &'a [f32],
    pub w_decay: &'a [f32],
    pub k_hat: &'a [f32],
    pub v: &'a [f32],
    pub kk: &'a [f32],
    pub a: &'a [f32],
    pub y_ref: &'a [f32],
}

/// Telemetria emitida pela sonda para um token aceito.
#[derive(Clone, Debug)]
pub struct WkvProbeSnapshot {
    layer_ix: usize,
    head_ix: usize,
    head_dim: usize,
    format: FixedFormat,
    backend_name: &'static str,
    y_mae: f32,
    y_max_abs_err: f32,
    s_drift_l2: f32,
    s_max_abs_err: f32,
    saturations: usize,
    mult_ops: usize,
    add_ops: usize,
    decay_rms: f32,
    delta_rms: f32,
    write_rms: f32,
    read_rms: f32,
    /// Mapa `|S_ref - S_hw|` (`head_dim * head_dim`) quando solicitado para a UI.
    diff_map: Vec<f32>,
}

impl WkvProbeSnapshot {
    #[must_use]
    pub const fn layer_ix(&self) -> usize {
        self.layer_ix
    }

    #[must_use]
    pub const fn head_ix(&self) -> usize {
        self.head_ix
    }

    #[must_use]
    pub const fn head_dim(&self) -> usize {
        self.head_dim
    }

    #[must_use]
    pub const fn format(&self) -> FixedFormat {
        self.format
    }

    #[must_use]
    pub const fn backend_name(&self) -> &'static str {
        self.backend_name
    }

    #[must_use]
    pub const fn y_mae(&self) -> f32 {
        self.y_mae
    }

    #[must_use]
    pub const fn y_max_abs_err(&self) -> f32 {
        self.y_max_abs_err
    }

    #[must_use]
    pub const fn s_drift_l2(&self) -> f32 {
        self.s_drift_l2
    }

    #[must_use]
    pub const fn s_max_abs_err(&self) -> f32 {
        self.s_max_abs_err
    }

    #[must_use]
    pub const fn saturations(&self) -> usize {
        self.saturations
    }

    #[must_use]
    pub const fn mult_ops(&self) -> usize {
        self.mult_ops
    }

    #[must_use]
    pub const fn add_ops(&self) -> usize {
        self.add_ops
    }

    #[must_use]
    pub const fn decay_rms(&self) -> f32 {
        self.decay_rms
    }

    #[must_use]
    pub const fn delta_rms(&self) -> f32 {
        self.delta_rms
    }

    #[must_use]
    pub const fn write_rms(&self) -> f32 {
        self.write_rms
    }

    #[must_use]
    pub const fn read_rms(&self) -> f32 {
        self.read_rms
    }

    #[must_use]
    pub fn diff_map(&self) -> &[f32] {
        &self.diff_map
    }
}

/// Interface comum para o emulador em ponto fixo, Verilator ou FPGA USB/UART.
pub trait WkvHardwareProbe {
    fn name(&self) -> &'static str;
    fn reset(&mut self);
    fn seed_state(&mut self, s_ref: &[f32]);
    fn step(
        &mut self,
        tap: &WkvProbeTap<'_>,
        s_ref: Option<&[f32]>,
        include_diff_map: bool,
    ) -> WkvProbeSnapshot;
}

#[inline]
fn quantize_f32(value: f32, fmt: FixedFormat) -> (i16, bool) {
    let (lo, hi) = fmt.reg_bounds();
    if !value.is_finite() {
        if value.is_infinite() {
            let bound = if value.is_sign_positive() { hi } else { lo };
            return (i16::try_from(bound).unwrap_or(0), true);
        }
        return (0, true);
    }
    let scaled = (f64::from(value) * fmt.scale_f64()).round();
    let lo_f = lo as f64;
    let hi_f = hi as f64;
    let saturated = scaled < lo_f || scaled > hi_f;
    let clamped = scaled.clamp(lo_f, hi_f) as i64;
    (i16::try_from(clamped).unwrap_or(0), saturated)
}

#[inline]
fn shift_round_sat(acc: i64, fmt: FixedFormat) -> (i16, bool) {
    let shift = fmt.frac_bits();
    let mag = if shift == 0 {
        acc.unsigned_abs()
    } else {
        let half = 1_u64 << (shift - 1);
        acc.unsigned_abs().saturating_add(half) >> shift
    };
    let signed = if acc >= 0 {
        i64::try_from(mag).unwrap_or(i64::MAX)
    } else {
        let clamped_mag = mag.min(i64::MAX as u64);
        -i64::try_from(clamped_mag).unwrap_or(i64::MAX)
    };
    let (lo, hi) = fmt.reg_bounds();
    let saturated = signed < lo || signed > hi;
    let bounded = signed.clamp(lo, hi);
    (i16::try_from(bounded).unwrap_or(0), saturated)
}

/// Emulador em ponto fixo da atualização `wkv7_head_step_scalar`.
#[derive(Clone, Debug)]
pub struct FixedPointWkvCell {
    head_dim: usize,
    format: FixedFormat,
    s_hw: Vec<i16>,
    r_q: Vec<i16>,
    w_q: Vec<i16>,
    k_hat_q: Vec<i16>,
    v_q: Vec<i16>,
    kk_q: Vec<i16>,
    a_q: Vec<i16>,
    ak_q: Vec<i16>,
    y_hw: Vec<f32>,
}

impl FixedPointWkvCell {
    #[must_use]
    pub fn new(head_dim: usize, format: FixedFormat) -> Self {
        let mat_len = head_dim.saturating_mul(head_dim);
        Self {
            head_dim,
            format,
            s_hw: vec![0; mat_len],
            r_q: vec![0; head_dim],
            w_q: vec![0; head_dim],
            k_hat_q: vec![0; head_dim],
            v_q: vec![0; head_dim],
            kk_q: vec![0; head_dim],
            a_q: vec![0; head_dim],
            ak_q: vec![0; head_dim],
            y_hw: vec![0.0; head_dim],
        }
    }

    #[must_use]
    pub const fn format(&self) -> FixedFormat {
        self.format
    }

    pub fn set_format(&mut self, format: FixedFormat) {
        self.format = format;
    }

    #[must_use]
    pub fn state_q(&self) -> &[i16] {
        &self.s_hw
    }

    fn quantize_slice(src: &[f32], dst: &mut [i16], fmt: FixedFormat) -> usize {
        let mut sat = 0_usize;
        for (&x, out) in src.iter().zip(dst.iter_mut()) {
            let (q, is_sat) = quantize_f32(x, fmt);
            *out = q;
            sat = sat.saturating_add(usize::from(is_sat));
        }
        sat
    }
}

impl WkvHardwareProbe for FixedPointWkvCell {
    fn name(&self) -> &'static str {
        "fixed-point-sw"
    }

    fn reset(&mut self) {
        self.s_hw.fill(0);
        self.y_hw.fill(0.0);
    }

    fn seed_state(&mut self, s_ref: &[f32]) {
        let _ = Self::quantize_slice(s_ref, &mut self.s_hw, self.format);
    }

    fn step(
        &mut self,
        tap: &WkvProbeTap<'_>,
        s_ref: Option<&[f32]>,
        include_diff_map: bool,
    ) -> WkvProbeSnapshot {
        let hd = self.head_dim;
        let hd2 = hd.saturating_mul(hd);
        let fmt = self.format;
        let scale = fmt.scale_f64();
        let scale_sq = scale * scale;

        debug_assert_eq!(tap.r.len(), hd);
        debug_assert_eq!(tap.w_decay.len(), hd);
        debug_assert_eq!(tap.k_hat.len(), hd);
        debug_assert_eq!(tap.v.len(), hd);
        debug_assert_eq!(tap.kk.len(), hd);
        debug_assert_eq!(tap.a.len(), hd);
        debug_assert_eq!(tap.y_ref.len(), hd);

        let mut saturations = 0_usize;
        saturations = saturations.saturating_add(Self::quantize_slice(tap.r, &mut self.r_q, fmt));
        saturations =
            saturations.saturating_add(Self::quantize_slice(tap.w_decay, &mut self.w_q, fmt));
        saturations =
            saturations.saturating_add(Self::quantize_slice(tap.k_hat, &mut self.k_hat_q, fmt));
        saturations = saturations.saturating_add(Self::quantize_slice(tap.v, &mut self.v_q, fmt));
        saturations = saturations.saturating_add(Self::quantize_slice(tap.kk, &mut self.kk_q, fmt));
        saturations = saturations.saturating_add(Self::quantize_slice(tap.a, &mut self.a_q, fmt));

        // Estágio 1: ak[j] = a[j] * kk[j]
        for j in 0..hd {
            let prod = i64::from(self.a_q[j]) * i64::from(self.kk_q[j]);
            let (q, sat) = shift_round_sat(prod, fmt);
            self.ak_q[j] = q;
            saturations = saturations.saturating_add(usize::from(sat));
        }

        let mut decay_sq = 0.0_f64;
        let mut delta_sq = 0.0_f64;
        let mut write_sq = 0.0_f64;
        let mut read_sq = 0.0_f64;
        let mut y_abs_sum = 0.0_f64;
        let mut y_max_abs_err = 0.0_f32;

        // Estágios 2, 3 e 4: espelham a ordem de `wkv7_head_step_scalar`.
        for i in 0..hd {
            let row_base = i * hd;

            // Estágio 2: sa = sum_j S[i, j] * kk[j]
            let mut sa_acc = 0_i64;
            for j in 0..hd {
                let prod = i64::from(self.s_hw[row_base + j]) * i64::from(self.kk_q[j]);
                sa_acc = sa_acc.saturating_add(prod);
            }
            let (sa_q, sa_sat) = shift_round_sat(sa_acc, fmt);
            saturations = saturations.saturating_add(usize::from(sa_sat));
            let neg_sa = -i64::from(sa_q);
            let vi = i64::from(self.v_q[i]);

            // Estágio 3 + 4: S'[i, j] e acumulador y_out[i]
            let mut yi_acc = 0_i64;
            for j in 0..hd {
                let s_old = i64::from(self.s_hw[row_base + j]);
                let decay_term = s_old * i64::from(self.w_q[j]);
                let delta_term = neg_sa * i64::from(self.ak_q[j]);
                let write_term = vi * i64::from(self.k_hat_q[j]);

                let d_f = (decay_term as f64) / scale_sq;
                let dl_f = (delta_term as f64) / scale_sq;
                let w_f = (write_term as f64) / scale_sq;
                decay_sq += d_f * d_f;
                delta_sq += dl_f * dl_f;
                write_sq += w_f * w_f;

                let updated_acc = decay_term
                    .saturating_add(delta_term)
                    .saturating_add(write_term);
                let (s_new, s_sat) = shift_round_sat(updated_acc, fmt);
                self.s_hw[row_base + j] = s_new;
                saturations = saturations.saturating_add(usize::from(s_sat));

                let read_prod = i64::from(s_new) * i64::from(self.r_q[j]);
                yi_acc = yi_acc.saturating_add(read_prod);
            }

            let (y_q, y_sat) = shift_round_sat(yi_acc, fmt);
            saturations = saturations.saturating_add(usize::from(y_sat));
            let y_f64 = f64::from(y_q) / scale;
            let y_val = y_f64 as f32;
            self.y_hw[i] = y_val;
            read_sq += y_f64 * y_f64;

            let err = (y_val - tap.y_ref[i]).abs();
            y_abs_sum += f64::from(err);
            if err > y_max_abs_err {
                y_max_abs_err = err;
            }
        }

        let mut s_err_sq = 0.0_f64;
        let mut s_max_abs_err = 0.0_f32;
        let mut diff_map = if include_diff_map && s_ref.is_some_and(|s| s.len() == hd2) {
            Vec::with_capacity(hd2)
        } else {
            Vec::new()
        };

        if let Some(ref_mat) = s_ref.filter(|s| s.len() == hd2) {
            for (&s_r, &s_q) in ref_mat.iter().zip(self.s_hw.iter()) {
                let s_hw_f = (f64::from(s_q) / scale) as f32;
                let diff = (s_r - s_hw_f).abs();
                s_err_sq += f64::from(diff) * f64::from(diff);
                if diff > s_max_abs_err {
                    s_max_abs_err = diff;
                }
                if include_diff_map {
                    diff_map.push(diff);
                }
            }
        }

        let inv_hd = if hd > 0 { 1.0 / (hd as f64) } else { 0.0 };
        let inv_hd2 = if hd2 > 0 { 1.0 / (hd2 as f64) } else { 0.0 };

        WkvProbeSnapshot {
            layer_ix: tap.layer_ix,
            head_ix: tap.head_ix,
            head_dim: hd,
            format: fmt,
            backend_name: self.name(),
            y_mae: (y_abs_sum * inv_hd) as f32,
            y_max_abs_err,
            s_drift_l2: s_err_sq.sqrt() as f32,
            s_max_abs_err,
            saturations,
            mult_ops: hd2.saturating_mul(5).saturating_add(hd),
            add_ops: hd2.saturating_mul(4),
            decay_rms: (decay_sq * inv_hd2).sqrt() as f32,
            delta_rms: (delta_sq * inv_hd2).sqrt() as f32,
            write_rms: (write_sq * inv_hd2).sqrt() as f32,
            read_rms: (read_sq * inv_hd).sqrt() as f32,
            diff_map,
        }
    }
}

/// Estado sincronizado da sonda anexado a um [`crate::rwkv7::Rwkv7State`].
///
/// Como implementa `Clone`, acompanha automaticamente os rollbacks do `chunk4`.
#[derive(Clone, Debug)]
pub struct WkvProbeTracker {
    layer_ix: usize,
    head_ix: usize,
    reset_gen: u16,
    capture_diff: bool,
    cell: FixedPointWkvCell,
    last_single: Option<WkvProbeSnapshot>,
    last_chunk4: [Option<WkvProbeSnapshot>; 4],
}

impl WkvProbeTracker {
    #[must_use]
    pub fn new(
        layer_ix: usize,
        head_ix: usize,
        head_dim: usize,
        format: FixedFormat,
        reset_gen: u16,
    ) -> Self {
        Self {
            layer_ix,
            head_ix,
            reset_gen,
            capture_diff: true,
            cell: FixedPointWkvCell::new(head_dim, format),
            last_single: None,
            last_chunk4: [None, None, None, None],
        }
    }

    #[must_use]
    pub const fn layer_ix(&self) -> usize {
        self.layer_ix
    }

    #[must_use]
    pub const fn head_ix(&self) -> usize {
        self.head_ix
    }

    #[must_use]
    pub const fn format(&self) -> FixedFormat {
        self.cell.format()
    }

    #[must_use]
    pub const fn reset_gen(&self) -> u16 {
        self.reset_gen
    }

    #[must_use]
    pub const fn matches_config(
        &self,
        layer_ix: usize,
        head_ix: usize,
        format: FixedFormat,
        reset_gen: u16,
    ) -> bool {
        self.layer_ix == layer_ix
            && self.head_ix == head_ix
            && self.cell.format() as u8 == format as u8
            && self.reset_gen == reset_gen
    }

    pub fn seed_state(&mut self, s_ref: &[f32]) {
        self.cell.seed_state(s_ref);
    }

    pub fn record_single(&mut self, tap: &WkvProbeTap<'_>, s_ref: &[f32]) {
        let snap = self.cell.step(tap, Some(s_ref), self.capture_diff);
        self.last_single = Some(snap);
    }

    pub fn record_chunk4(&mut self, slot: usize, tap: &WkvProbeTap<'_>, s_ref: &[f32]) {
        let snap = self.cell.step(tap, Some(s_ref), self.capture_diff);
        if let Some(dst) = self.last_chunk4.get_mut(slot) {
            *dst = Some(snap);
        }
    }

    #[must_use]
    pub fn last_single(&self) -> Option<WkvProbeSnapshot> {
        self.last_single.clone()
    }

    #[must_use]
    pub fn last_chunk4(&self, slot: usize) -> Option<WkvProbeSnapshot> {
        self.last_chunk4.get(slot).and_then(Clone::clone)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[allow(clippy::too_many_arguments)]
    fn scalar_f32_step(
        s_mat: &mut [f32],
        r: &[f32],
        w_decay: &[f32],
        k_hat: &[f32],
        v: &[f32],
        kk: &[f32],
        a: &[f32],
        y_out: &mut [f32],
    ) {
        let hd = r.len();
        let mut ak = vec![0.0_f32; hd];
        for j in 0..hd {
            ak[j] = a[j] * kk[j];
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
                let updated = vi.mul_add(k_hat[j], neg_sa.mul_add(ak[j], row[j] * w_decay[j]));
                row[j] = updated;
                yi = updated.mul_add(r[j], yi);
            }
            y_out[i] = yi;
        }
    }

    fn make_vectors(hd: usize, step_ix: usize) -> [Vec<f32>; 6] {
        let f = step_ix as f32;
        let wave = |phase: f32, amp: f32| -> Vec<f32> {
            (0..hd)
                .map(|j| amp * ((j as f32 * 0.37) + f * 0.71 + phase).sin())
                .collect()
        };
        let w_decay = (0..hd)
            .map(|j| 0.85 + 0.10 * ((j as f32 * 0.23) + f * 0.19).cos())
            .collect();
        [
            wave(0.1, 0.35), // r
            w_decay,         // w_decay
            wave(1.2, 0.25), // k_hat
            wave(2.3, 0.45), // v
            wave(3.4, 0.20), // kk
            wave(4.5, 0.60), // a
        ]
    }

    #[test]
    fn fixed_point_q4_12_tracks_f32_closely_over_multiple_steps() {
        let hd = 64_usize;
        let mut s_ref = vec![0.0_f32; hd * hd];
        let mut y_ref = vec![0.0_f32; hd];
        let mut cell = FixedPointWkvCell::new(hd, FixedFormat::Q4f12);

        let mut last = None;
        for step_ix in 0..8 {
            let [r, w_decay, k_hat, v, kk, a] = make_vectors(hd, step_ix);
            scalar_f32_step(&mut s_ref, &r, &w_decay, &k_hat, &v, &kk, &a, &mut y_ref);
            let tap = WkvProbeTap {
                layer_ix: 3,
                head_ix: 7,
                r: &r,
                w_decay: &w_decay,
                k_hat: &k_hat,
                v: &v,
                kk: &kk,
                a: &a,
                y_ref: &y_ref,
            };
            last = Some(cell.step(&tap, Some(&s_ref), step_ix == 7));
        }

        let snap = last.expect("ao menos um passo executado");
        assert_eq!(snap.layer_ix(), 3);
        assert_eq!(snap.head_ix(), 7);
        assert_eq!(snap.mult_ops(), 20_544);
        assert_eq!(snap.add_ops(), 16_384);
        assert_eq!(snap.saturations(), 0);
        assert_eq!(snap.diff_map().len(), hd * hd);
        assert!(snap.y_mae() < 0.01, "y_mae={}", snap.y_mae());
        assert!(
            snap.s_max_abs_err() < 0.01,
            "s_max_abs_err={}",
            snap.s_max_abs_err()
        );
    }

    #[test]
    fn q4_4_shows_larger_error_and_saturation_than_q4_12() {
        let hd = 8_usize;
        let [r, w_decay, k_hat, v, kk, a] = make_vectors(hd, 2);

        let mut s_ref = vec![0.0_f32; hd * hd];
        let mut y_ref = vec![0.0_f32; hd];
        scalar_f32_step(&mut s_ref, &r, &w_decay, &k_hat, &v, &kk, &a, &mut y_ref);

        let tap = WkvProbeTap {
            layer_ix: 0,
            head_ix: 0,
            r: &r,
            w_decay: &w_decay,
            k_hat: &k_hat,
            v: &v,
            kk: &kk,
            a: &a,
            y_ref: &y_ref,
        };
        let mut cell12 = FixedPointWkvCell::new(hd, FixedFormat::Q4f12);
        let mut cell4 = FixedPointWkvCell::new(hd, FixedFormat::Q4f4);
        let s12 = cell12.step(&tap, Some(&s_ref), false);
        let s4 = cell4.step(&tap, Some(&s_ref), false);
        assert!(s4.y_mae() > s12.y_mae());

        let v_big = vec![9.5_f32; hd];
        let mut y_big = vec![0.0_f32; hd];
        scalar_f32_step(
            &mut s_ref, &r, &w_decay, &k_hat, &v_big, &kk, &a, &mut y_big,
        );
        let tap_big = WkvProbeTap {
            layer_ix: 0,
            head_ix: 0,
            r: &r,
            w_decay: &w_decay,
            k_hat: &k_hat,
            v: &v_big,
            kk: &kk,
            a: &a,
            y_ref: &y_big,
        };
        let sat_snap = cell4.step(&tap_big, Some(&s_ref), false);
        assert!(sat_snap.saturations() > 0);
    }

    #[test]
    fn seed_state_aligns_hw_matrix_with_ref() {
        let hd = 4_usize;
        let s_ref: Vec<f32> = (0..hd * hd).map(|i| (i as f32 - 8.0) * 0.25).collect();
        let zeros = vec![0.0_f32; hd];
        let ones = vec![1.0_f32; hd];
        let mut expected = s_ref.clone();
        let mut y_ref = vec![0.0_f32; hd];
        scalar_f32_step(
            &mut expected,
            &zeros,
            &ones,
            &zeros,
            &zeros,
            &zeros,
            &zeros,
            &mut y_ref,
        );

        let mut cell = FixedPointWkvCell::new(hd, FixedFormat::Q4f12);
        cell.seed_state(&s_ref);
        let tap = WkvProbeTap {
            layer_ix: 0,
            head_ix: 0,
            r: &zeros,
            w_decay: &ones,
            k_hat: &zeros,
            v: &zeros,
            kk: &zeros,
            a: &zeros,
            y_ref: &y_ref,
        };
        let snap = cell.step(&tap, Some(&expected), true);
        assert!(snap.s_max_abs_err() < 1e-3);
        assert_eq!(snap.saturations(), 0);
    }

    #[test]
    fn shift_round_sat_handles_extremes_and_ties() {
        assert_eq!(shift_round_sat(24, FixedFormat::Q4f4), (2, false));
        assert_eq!(shift_round_sat(-24, FixedFormat::Q4f4), (-2, false));
        assert_eq!(shift_round_sat(23, FixedFormat::Q4f4), (1, false));
        assert_eq!(shift_round_sat(-23, FixedFormat::Q4f4), (-1, false));
        assert_eq!(shift_round_sat(i64::MAX, FixedFormat::Q4f4), (127, true));
        assert_eq!(shift_round_sat(i64::MIN, FixedFormat::Q4f4), (-128, true));
    }

    #[test]
    fn probe_control_pack_unpack_roundtrips() {
        let ctrl = ProbeControl::new(true, FixedFormat::Q2f14, 23, 31, 8_191).bump_reset_gen();
        let unpacked = ProbeControl::unpack(ctrl.pack());
        assert_eq!(unpacked, ctrl);
        assert_eq!(unpacked.reset_gen(), 0);
        assert!(unpacked.is_enabled());
        assert_eq!(unpacked.format(), FixedFormat::Q2f14);
        assert_eq!(unpacked.layer_ix(), 23);
        assert_eq!(unpacked.head_ix(), 31);
    }
}
