//! Telemetria leve e opt-in da inferencia RWKV-7 + ROSA.
//!
//! Quando desativada (`None`), nao executa nenhuma alocacao nem calculo extra no hot path.

use crate::wkv_probe::WkvProbeSnapshot;

/// Candidato de token com logit bruto e probabilidade softmax real sobre o vocabulario.
#[derive(Debug, Clone)]
pub struct TopTokenProb {
    pub token_id: usize,
    pub text: String,
    pub prob: f32,
    pub logit: f32,
}

/// Origem do token emitido no passo atual.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenOrigin {
    /// Decodificacao padrao 1-a-1.
    Normal,
    /// Aceito via especulacao ROSA + `chunk4`.
    RosaSpeculative,
}

/// Snapshot compacto de um passo de geracao para visualizacao em tempo real.
#[derive(Debug, Clone)]
pub struct LiveStepSnapshot {
    pub step_index: usize,
    pub token_id: usize,
    pub token_text: String,
    pub origin: TokenOrigin,
    pub instant_tps: f64,
    pub n_layers: usize,
    pub n_heads: usize,
    /// RMS (energia) de cada cabeca WKV-7 (`n_layers * n_heads`).
    pub head_energies: Vec<f32>,
    /// Variacao absoluta `|RMS_t - RMS_{t-1}|` por cabeca (`n_layers * n_heads`).
    pub head_deltas: Vec<f32>,
    /// Top-K tokens candidatos do ultimo vetor de logits.
    pub top_tokens: Vec<TopTokenProb>,
    pub rosa_tokens: usize,
    pub rosa_states: usize,
    pub state_bytes: usize,
    pub total_tokens_seen: usize,
    /// Telemetria opcional da sonda WKV-7 em ponto fixo para 1 cabeca.
    pub hw_probe: Option<WkvProbeSnapshot>,
}

/// Extrai os `k` maiores logits e suas probabilidades softmax exatas sobre todo o vocabulario.
#[must_use]
pub fn extract_top_tokens<F>(logits: &[f32], k: usize, mut decode_token: F) -> Vec<TopTokenProb>
where
    F: FnMut(usize) -> String,
{
    if logits.is_empty() || k == 0 {
        return Vec::new();
    }

    let mut max_logit = f32::NEG_INFINITY;
    let mut top: Vec<(usize, f32)> = Vec::with_capacity(k + 1);
    let mut min_top = f32::NEG_INFINITY;

    for (idx, &val) in logits.iter().enumerate() {
        if !val.is_finite() {
            continue;
        }
        if val > max_logit {
            max_logit = val;
        }
        if top.len() < k || val > min_top {
            top.push((idx, val));
            if top.len() > k {
                let mut worst = 0_usize;
                for i in 1..top.len() {
                    if top[i].1 < top[worst].1 {
                        worst = i;
                    }
                }
                top.swap_remove(worst);
                min_top = top.iter().map(|&(_, v)| v).fold(f32::INFINITY, f32::min);
            }
        }
    }

    if !max_logit.is_finite() {
        return Vec::new();
    }

    let mut sum_exp = 0.0_f64;
    for &val in logits {
        if val.is_finite() {
            sum_exp += f64::from(val - max_logit).exp();
        }
    }
    if sum_exp <= 0.0 || !sum_exp.is_finite() {
        return Vec::new();
    }

    top.sort_by(|a, b| b.1.total_cmp(&a.1));
    top.into_iter()
        .map(|(token_id, logit)| {
            let prob = (f64::from(logit - max_logit).exp() / sum_exp) as f32;
            TopTokenProb {
                token_id,
                text: decode_token(token_id),
                prob,
                logit,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_top_tokens_returns_sorted_valid_probabilities() {
        let logits = [0.5_f32, 3.0, -1.0, 2.0, 1.0];
        let top = extract_top_tokens(&logits, 3, |id| format!("t{id}"));
        assert_eq!(top.len(), 3);
        assert_eq!(top[0].token_id, 1);
        assert_eq!(top[1].token_id, 3);
        assert_eq!(top[2].token_id, 4);
        assert!(top[0].prob > top[1].prob && top[1].prob > top[2].prob);
        let sum: f32 = top.iter().map(|t| t.prob).sum();
        assert!(sum > 0.0 && sum <= 1.0001);
    }
}
