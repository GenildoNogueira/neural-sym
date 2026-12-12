//! ROSA (*Rapid Online Suffix Automaton*) em Rust 100% seguro.
//!
//! Implementa o operador online de sufixo mais longo descrito no RWKV-8 ROSA:
//! a cada token `x_i`, encontra o maior sufixo idêntico anterior `x[j-m..=j] == x[i-m..=i]`
//! (desempatando pela ocorrência mais recente `j < i`) e devolve `x[j + 1]`,
//! além do comprimento `match_len` e da posição `end_pos` para uso em:
//! - **ROSA-Speculative Decoding** (rascunho de 3 tokens para `forward_hidden_chunk4`);
//! - **ROSA-Logit Bias** (recuperação exata NIAH/MQAR em checkpoints congelados).

use std::collections::HashMap;

const SMALL_EDGE_LIMIT: usize = 8;

/// Resultado de uma consulta online no autômato ROSA após inserir o token `x_i`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RosaMatch {
    /// Token imediatamente seguinte à melhor ocorrência histórica (`x[end_pos + 1]`).
    pub token: u32,
    /// Comprimento do maior sufixo idêntico casado (`m* + 1 >= 1`).
    pub match_len: usize,
    /// Índice `j* < i` no histórico onde o sufixo casado terminou.
    pub end_pos: usize,
}

#[derive(Debug, Clone, Default)]
enum Edges {
    #[default]
    Empty,
    One(u32, usize),
    Small(Vec<(u32, usize)>),
    Map(HashMap<u32, usize>),
}

impl Edges {
    #[inline]
    fn get(&self, tok: u32) -> Option<usize> {
        match self {
            Self::Empty => None,
            Self::One(k, v) => (*k == tok).then_some(*v),
            Self::Small(entries) => entries.iter().find(|(k, _)| *k == tok).map(|(_, v)| *v),
            Self::Map(map) => map.get(&tok).copied(),
        }
    }

    #[inline]
    fn insert(&mut self, tok: u32, target: usize) {
        match self {
            Self::Empty => {
                *self = Self::One(tok, target);
            }
            Self::One(k, v) => {
                if *k == tok {
                    *v = target;
                } else {
                    *self = Self::Small(vec![(*k, *v), (tok, target)]);
                }
            }
            Self::Small(entries) => {
                for (k, v) in entries.iter_mut() {
                    if *k == tok {
                        *v = target;
                        return;
                    }
                }
                if entries.len() < SMALL_EDGE_LIMIT {
                    entries.push((tok, target));
                } else {
                    let mut map = HashMap::with_capacity(entries.len() + 1);
                    for &(k, v) in entries.iter() {
                        map.insert(k, v);
                    }
                    map.insert(tok, target);
                    *self = Self::Map(map);
                }
            }
            Self::Map(map) => {
                map.insert(tok, target);
            }
        }
    }
}

#[derive(Debug, Clone)]
struct SamState {
    edges: Edges,
    link: Option<usize>,
    length: usize,
    endpos: Option<usize>,
}

/// Autômato de sufixos online (ROSA) de custo amortizado quase constante por token.
#[derive(Debug, Clone)]
pub struct RosaAutomaton {
    tokens: Vec<u32>,
    states: Vec<SamState>,
    last: usize,
    max_walk: Option<usize>,
}

impl Default for RosaAutomaton {
    fn default() -> Self {
        Self::new()
    }
}

impl RosaAutomaton {
    /// Cria um autômato vazio pronto para receber tokens.
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity(0)
    }

    /// Cria um autômato pré-alocado para `expected_tokens` tokens (`~2 * N + 1` estados).
    #[must_use]
    pub fn with_capacity(expected_tokens: usize) -> Self {
        let mut states = Vec::with_capacity(expected_tokens.saturating_mul(2).saturating_add(1));
        states.push(SamState {
            edges: Edges::Empty,
            link: None,
            length: 0,
            endpos: None,
        });
        Self {
            tokens: Vec::with_capacity(expected_tokens),
            states,
            last: 0,
            max_walk: None,
        }
    }

    /// Define um limite opcional de passos nos *suffix links* para blindar entradas
    /// patologicamente repetitivas contra o pior caso $O(n^2)$. `None` mantém ROSA exato.
    #[must_use]
    pub const fn with_max_walk(mut self, max_walk: Option<usize>) -> Self {
        self.max_walk = max_walk;
        self
    }

    /// Reinicia o autômato reaproveitando a capacidade já alocada.
    pub fn reset(&mut self) {
        self.tokens.clear();
        self.states.clear();
        self.states.push(SamState {
            edges: Edges::Empty,
            link: None,
            length: 0,
            endpos: None,
        });
        self.last = 0;
    }

    /// Número de tokens já inseridos no histórico.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Quantidade atual de estados no autômato de sufixos (`<= 2 * len() + 1`).
    #[inline]
    #[must_use]
    pub fn state_count(&self) -> usize {
        self.states.len()
    }

    /// Histórico bruto de tokens inseridos.
    #[inline]
    #[must_use]
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Insere o próximo token `tok` no autômato e devolve a predição ROSA exata
    /// para a posição recém-inserida (ou `None` se nenhum sufixo apareceu antes).
    pub fn push(&mut self, tok: u32) -> Option<RosaMatch> {
        let i = self.tokens.len();
        self.tokens.push(tok);

        let cur = self.states.len();
        let cur_len = self.states[self.last].length + 1;
        self.states.push(SamState {
            edges: Edges::Empty,
            link: None,
            length: cur_len,
            endpos: None,
        });

        let mut p = Some(self.last);
        while let Some(pi) = p {
            if self.states[pi].edges.get(tok).is_some() {
                break;
            }
            self.states[pi].edges.insert(tok, cur);
            p = self.states[pi].link;
        }

        match p {
            None => {
                self.states[cur].link = Some(0);
            }
            Some(pi) => {
                let Some(q) = self.states[pi].edges.get(tok) else {
                    self.states[cur].link = Some(0);
                    self.last = cur;
                    return None;
                };
                if self.states[pi].length + 1 == self.states[q].length {
                    self.states[cur].link = Some(q);
                } else {
                    let clone = self.states.len();
                    let cloned_state = SamState {
                        edges: self.states[q].edges.clone(),
                        link: self.states[q].link,
                        length: self.states[pi].length + 1,
                        endpos: self.states[q].endpos,
                    };
                    self.states.push(cloned_state);

                    let mut walker = Some(pi);
                    while let Some(wi) = walker {
                        if self.states[wi].edges.get(tok) != Some(q) {
                            break;
                        }
                        self.states[wi].edges.insert(tok, clone);
                        walker = self.states[wi].link;
                    }
                    self.states[q].link = Some(clone);
                    self.states[cur].link = Some(clone);
                }
            }
        }

        self.last = cur;

        // Passo 1: procura o ancestral mais profundo (maior `length`) que já ocorreu antes (`endpos.is_some()`).
        let mut found = None;
        let mut v = Some(cur);
        let mut steps = 0_usize;
        while let Some(vi) = v {
            if let Some(limit) = self.max_walk
                && steps >= limit
            {
                break;
            }
            let st = &self.states[vi];
            if st.length > 0
                && let Some(j) = st.endpos
                && let Some(&next_tok) = self.tokens.get(j + 1)
            {
                found = Some(RosaMatch {
                    token: next_tok,
                    match_len: st.length,
                    end_pos: j,
                });
                break;
            }
            v = st.link;
            steps += 1;
        }

        // Passo 2: propaga o novo `endpos = i` subindo pelos suffix links até alcançar um estado já atualizado.
        let mut v = Some(cur);
        let mut steps = 0_usize;
        while let Some(vi) = v {
            if let Some(limit) = self.max_walk
                && steps >= limit
            {
                break;
            }
            if self.states[vi].endpos.is_some_and(|prev| prev >= i) {
                break;
            }
            self.states[vi].endpos = Some(i);
            v = self.states[vi].link;
            steps += 1;
        }

        found
    }

    /// Insere uma fatia de tokens (ex.: prompt de prefill) e retorna o casamento do último token.
    pub fn extend_tokens(&mut self, tokens: &[u32]) -> Option<RosaMatch> {
        let mut last = None;
        for &tok in tokens {
            last = self.push(tok);
        }
        last
    }

    /// Propõe até `out.len()` tokens de rascunho contíguos a partir da melhor ocorrência histórica
    /// (`x[end_pos + 1 .. end_pos + 1 + k]`), sem mutar o autômato.
    ///
    /// Ideal para alimentar `forward_hidden_chunk4` (`[tok_atual, d0, d1, d2]`) quando
    /// `match_len >= min_match_len`.
    #[must_use]
    pub fn propose_draft(
        &self,
        last_match: Option<RosaMatch>,
        min_match_len: usize,
        out: &mut [u32],
    ) -> usize {
        let Some(m) = last_match else {
            return 0;
        };
        if m.match_len < min_match_len || out.is_empty() {
            return 0;
        }
        let start = m.end_pos + 1;
        let available = self.tokens.len().saturating_sub(start);
        let count = available.min(out.len());
        out[..count].copy_from_slice(&self.tokens[start..start + count]);
        count
    }
}

/// Política de viés nos logits para experimentos de recuperação exata (NIAH/MQAR)
/// em checkpoints RWKV-7 congelados (sem treinamento de `E_rosa`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RosaLogitBiasConfig {
    /// Só aplica viés se o sufixo casado tiver pelo menos `min_match_len` tokens consecutivos.
    pub min_match_len: usize,
    /// Viés inicial aplicado quando `match_len == min_match_len`.
    pub base_bias: f32,
    /// Incremento adicional para cada token acima de `min_match_len`.
    pub per_extra_token: f32,
    /// Limite superior do viés aplicado ao logit.
    pub max_bias: f32,
}

impl Default for RosaLogitBiasConfig {
    fn default() -> Self {
        Self {
            min_match_len: 3,
            base_bias: 2.5,
            per_extra_token: 1.0,
            max_bias: 8.0,
        }
    }
}

impl RosaLogitBiasConfig {
    /// Calcula o delta de logit para um dado `match_len`.
    #[inline]
    #[must_use]
    pub fn bias_for_match_len(&self, match_len: usize) -> f32 {
        if match_len < self.min_match_len {
            return 0.0;
        }
        let extra = match_len.saturating_sub(self.min_match_len);
        let extra_f32 = f32::from(u16::try_from(extra).unwrap_or(u16::MAX));
        (self.base_bias + extra_f32 * self.per_extra_token).min(self.max_bias)
    }

    /// Aplica o viés ROSA diretamente sobre `logits` e devolve o delta efetivamente somado.
    #[inline]
    pub fn apply_to_logits(&self, m: Option<RosaMatch>, logits: &mut [f32]) -> f32 {
        let Some(m) = m else {
            return 0.0;
        };
        let bias = self.bias_for_match_len(m.match_len);
        if bias <= 0.0 {
            return 0.0;
        }
        if let Ok(idx) = usize::try_from(m.token)
            && let Some(slot) = logits.get_mut(idx)
        {
            *slot += bias;
            return bias;
        }
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Referência matemática direta $O(n^3)$:
    /// $(m^*, j^*) = \arg\max_{j < i,\; m \ge 0,\; x[j-m..=j] == x[i-m..=i]} (m, j)$.
    fn rosa_bruteforce(seq: &[u32]) -> Vec<Option<RosaMatch>> {
        let mut out = Vec::with_capacity(seq.len());
        for i in 0..seq.len() {
            let mut best: Option<(usize, usize)> = None;
            for j in 0..i {
                let mut m = 0_usize;
                while j >= m && i >= m && seq[j - m] == seq[i - m] {
                    m += 1;
                }
                if m > 0 {
                    let cand = (m, j);
                    if best.is_none_or(|prev| cand > prev) {
                        best = Some(cand);
                    }
                }
            }
            out.push(best.map(|(match_len, end_pos)| RosaMatch {
                token: seq[end_pos + 1],
                match_len,
                end_pos,
            }));
        }
        out
    }

    #[test]
    fn online_rosa_matches_exact_bruteforce_definition() {
        let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next_u32 = || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            u32::try_from(seed >> 33).unwrap_or(0)
        };

        for vocab in [2_u32, 3, 5, 17, 64] {
            for len in [1_usize, 5, 16, 48, 96] {
                let seq: Vec<u32> = (0..len).map(|_| next_u32() % vocab).collect();
                let expected = rosa_bruteforce(&seq);

                let mut rosa = RosaAutomaton::with_capacity(len);
                for (idx, &tok) in seq.iter().enumerate() {
                    let got = rosa.push(tok);
                    assert_eq!(
                        got, expected[idx],
                        "divergência em vocab={vocab} len={len} idx={idx}"
                    );
                }
                assert!(rosa.state_count() <= 2 * len + 1);
            }
        }
    }

    #[test]
    fn niah_recovers_exact_needle_after_long_distractor() {
        let mut rosa = RosaAutomaton::with_capacity(4_200);
        // Agulha no início: chave [100, 101, 102, 103] -> valor [9001, 9002, 9003]
        let needle = [100_u32, 101, 102, 103, 9001, 9002, 9003];
        let _ = rosa.extend_tokens(&needle);

        // 4.000 tokens de distração que não colidem com a agulha
        for k in 0_u32..4_000 {
            let _ = rosa.push(200 + (k % 500));
        }

        // Consulta lá na frente com o mesmo prefixo da agulha
        let m = rosa.extend_tokens(&[100, 101, 102, 103]);
        assert_eq!(
            m,
            Some(RosaMatch {
                token: 9001,
                match_len: 4,
                end_pos: 3,
            })
        );

        let mut draft = [0_u32; 3];
        let n = rosa.propose_draft(m, 3, &mut draft);
        assert_eq!(n, 3);
        assert_eq!(draft, [9001, 9002, 9003]);
    }

    #[test]
    fn logit_bias_respects_min_match_and_cap() {
        let cfg = RosaLogitBiasConfig {
            min_match_len: 3,
            base_bias: 2.0,
            per_extra_token: 1.5,
            max_bias: 5.0,
        };
        let mut logits = [0.0_f32; 16];

        // Curto demais -> nenhum viés
        let short = Some(RosaMatch {
            token: 4,
            match_len: 2,
            end_pos: 1,
        });
        assert_eq!(cfg.apply_to_logits(short, &mut logits), 0.0);
        assert_eq!(logits[4], 0.0);

        // match_len = 3 -> base_bias = 2.0
        let exact = Some(RosaMatch {
            token: 4,
            match_len: 3,
            end_pos: 10,
        });
        assert_eq!(cfg.apply_to_logits(exact, &mut logits), 2.0);
        assert_eq!(logits[4], 2.0);

        // match_len = 20 -> limitado por max_bias = 5.0
        let long = Some(RosaMatch {
            token: 7,
            match_len: 20,
            end_pos: 30,
        });
        assert_eq!(cfg.apply_to_logits(long, &mut logits), 5.0);
        assert_eq!(logits[7], 5.0);
    }

    #[test]
    fn reset_clears_previous_history_completely() {
        let mut rosa = RosaAutomaton::new();
        let _ = rosa.extend_tokens(&[1, 2, 3, 4]);
        assert_eq!(rosa.len(), 4);

        rosa.reset();
        assert!(rosa.is_empty());
        assert_eq!(rosa.state_count(), 1);
        assert_eq!(rosa.push(1), None);
        assert_eq!(rosa.push(2), None);
    }
}
