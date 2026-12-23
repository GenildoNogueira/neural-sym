use std::collections::VecDeque;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use llguidance::toktrie::{TokRxInfo, TokTrie, TokenId};
use ns_core::action::LlmAction;
use ns_core::error::LlmPortError;
use ns_core::fact::{Message, Role};
use ns_core::models::{QuantChoice, ResolvedModel};
use ns_core::ports::ConstrainedLlm;
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};

use crate::chat::{ChatRng, ChatSamplingConfig, ChatTurnStats, Utf8StreamBuffer, sample_logits};
use crate::error::LlmError;
use crate::telemetry::{LiveStepSnapshot, TokenOrigin, extract_top_tokens};
use crate::wkv_probe::{ProbeControl, WkvProbeSnapshot, WkvProbeTap, WkvProbeTracker};
use crate::isa::{Expect, Op, Sym, decode_one, expect};
use crate::isa_bank::{
    NeuralEntityBank, SlotFilter, extract_prompt_entities, find_entity_token_span,
};
use crate::nsq4::{Nsq4Archive, Nsq4TensorKind, Nsq4Writer, WeightBuf};
use crate::quant::{PreparedInput, QuantFormat, QuantizedMatrix};
use crate::rosa::RosaAutomaton;
use crate::{SparseMoeFfn, SparseMoeScratch};

#[cfg(feature = "profile-stages")]
mod stage_prof {
    use std::sync::atomic::{AtomicU64, Ordering};

    pub struct StageProfile {
        pub tokens: AtomicU64,
        pub total_ns: AtomicU64,
        pub norms_shift_ns: AtomicU64,
        pub att_proj_ns: AtomicU64,
        pub att_loras_ns: AtomicU64,
        pub wkv7_state_ns: AtomicU64,
        pub ffn_key_ns: AtomicU64,
        pub ffn_value_ns: AtomicU64,
    }

    impl StageProfile {
        const fn new() -> Self {
            Self {
                tokens: AtomicU64::new(0),
                total_ns: AtomicU64::new(0),
                norms_shift_ns: AtomicU64::new(0),
                att_proj_ns: AtomicU64::new(0),
                att_loras_ns: AtomicU64::new(0),
                wkv7_state_ns: AtomicU64::new(0),
                ffn_key_ns: AtomicU64::new(0),
                ffn_value_ns: AtomicU64::new(0),
            }
        }
    }

    pub static STATS: StageProfile = StageProfile::new();

    pub fn reset() {
        STATS.tokens.store(0, Ordering::Relaxed);
        STATS.total_ns.store(0, Ordering::Relaxed);
        STATS.norms_shift_ns.store(0, Ordering::Relaxed);
        STATS.att_proj_ns.store(0, Ordering::Relaxed);
        STATS.att_loras_ns.store(0, Ordering::Relaxed);
        STATS.wkv7_state_ns.store(0, Ordering::Relaxed);
        STATS.ffn_key_ns.store(0, Ordering::Relaxed);
        STATS.ffn_value_ns.store(0, Ordering::Relaxed);
    }

    pub fn print_report() {
        let toks = STATS.tokens.load(Ordering::Relaxed);
        if toks == 0 {
            return;
        }
        let total = STATS.total_ns.load(Ordering::Relaxed).max(1);
        let rows = [
            (
                "norms + emb + shift",
                STATS.norms_shift_ns.load(Ordering::Relaxed),
            ),
            (
                "att proj (r,k,v,o) ",
                STATS.att_proj_ns.load(Ordering::Relaxed),
            ),
            (
                "att LoRAs (w,a,v,g)",
                STATS.att_loras_ns.load(Ordering::Relaxed),
            ),
            (
                "WKV-7 state + GN   ",
                STATS.wkv7_state_ns.load(Ordering::Relaxed),
            ),
            (
                "ffn.key + ReLU^2   ",
                STATS.ffn_key_ns.load(Ordering::Relaxed),
            ),
            (
                "ffn.value (esparso)",
                STATS.ffn_value_ns.load(Ordering::Relaxed),
            ),
        ];
        let accounted: u64 = rows.iter().map(|(_, ns)| *ns).sum();
        let other = total.saturating_sub(accounted);

        let to_ms = |ns: u64| (ns as f64) / (toks as f64) / 1_000_000.0;
        let to_pct = |ns: u64| (ns as f64) * 100.0 / (total as f64);

        println!("\n=== Breakdown forward_hidden ({toks} tokens) ===");
        println!("{:<22} | {:>10} | {:>7}", "Etapa", "ms/tok", "%");
        println!("{:-<22}-+-{:-<10}-+-{:-<7}", "", "", "");
        for (name, ns) in rows {
            println!(
                "{:<22} | {:>7.3} ms | {:>6.1}%",
                name,
                to_ms(ns),
                to_pct(ns)
            );
        }
        println!(
            "{:<22} | {:>7.3} ms | {:>6.1}%",
            "outros / residual",
            to_ms(other),
            to_pct(other)
        );
        println!("{:-<22}-+-{:-<10}-+-{:-<7}", "", "", "");
        println!(
            "{:<22} | {:>7.3} ms |  100.0%",
            "TOTAL forward_hidden",
            to_ms(total)
        );
        println!("=================================================\n");
    }
}

pub fn reset_stage_profile() {
    #[cfg(feature = "profile-stages")]
    stage_prof::reset();
}

pub fn print_stage_profile() {
    #[cfg(feature = "profile-stages")]
    stage_prof::print_report();
}

#[cfg(feature = "profile-stages")]
macro_rules! prof_start {
    () => {
        std::time::Instant::now()
    };
}
#[cfg(not(feature = "profile-stages"))]
macro_rules! prof_start {
    () => {
        ()
    };
}

#[cfg(feature = "profile-stages")]
macro_rules! prof_lap {
    ($field:ident, $t:ident) => {{
        let now = std::time::Instant::now();
        stage_prof::STATS.$field.fetch_add(
            now.duration_since($t).as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        #[allow(unused_assignments)]
        {
            $t = now;
        }
    }};
}
#[cfg(not(feature = "profile-stages"))]
macro_rules! prof_lap {
    ($field:ident, $t:ident) => {{
        let _ = &mut $t;
    }};
}

const NEG_EXP_NEG_HALF: f32 = -0.606_530_66;
const ISA_OP_COUNT: usize = 9;
const ISA_CTL_COUNT: usize = 3;
const CTL_END: usize = 0;
const CTL_LIT_OPEN: usize = 1;
const CTL_LIT_CLOSE: usize = 2;
const MAX_ISA_REFLIST_ITEMS: usize = 16;
/// Prefixo oficial do RWKV-7 G1 para pular o raciocínio (`<think></think`, sem fechar o `>`).
/// Confira em `RWKV7-G1x-templates.txt` do model card se trocar de checkpoint.
const NO_THINK_SUFFIX: &str = " <think>\n</think>";
const THINK_SUFFIX: &str = " <think";
const STOP_TURN_MARKER: &str = "\n\nUser:";
const TM_SCOPE_CHUNK_ROWS: usize = 256;

fn default_arch() -> String {
    "rwkv7".to_owned()
}

fn default_vocab_file() -> String {
    "vocab.bin".to_owned()
}

const fn default_copy_dim() -> usize {
    0
}

const fn default_copy_max_len() -> usize {
    512
}

const fn default_group_norm_eps() -> f32 {
    64e-5
}

const fn default_isa_ptr_dim() -> usize {
    0
}

const fn default_isa_num_vocab() -> usize {
    64
}

const fn default_moe_top_k() -> usize {
    2
}

const fn fused_cm_chunk_rows(ffn_dim: usize) -> usize {
    let target = ffn_dim.div_ceil(16);
    if target > 256 { target } else { 256 }
}

/// Modo de decodificação usado por [`Rwkv7Llm`] em [`ConstrainedLlm::next_action`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DecodeMode {
    /// Usa ISA automaticamente quando o checkpoint tiver `isa_ptr_dim > 0`; caso contrário JSON.
    #[default]
    Auto,
    /// Força decodificação JSON via `llguidance`.
    Json,
    /// Força decodificação via Dual-Head ISA + `NeuralEntityBank` (Peças A + B + C).
    Isa,
}

/// Configuração do motor RWKV-v7 ("Goose") compatível 1:1 com `training/finetune_rwkv7_g1.py`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Rwkv7Config {
    #[serde(default = "default_arch")]
    pub arch: String,
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub head_dim: usize,
    pub ffn_dim: usize,
    pub decay_lora_dim: usize,
    pub a_lora_dim: usize,
    pub v_lora_dim: usize,
    pub gate_lora_dim: usize,
    pub bos_token_id: usize,
    pub eos_token_id: usize,
    pub layer_norm_eps: f32,
    #[serde(default = "default_group_norm_eps")]
    pub group_norm_eps: f32,
    #[serde(default = "default_vocab_file")]
    pub vocab_file: String,
    #[serde(default = "default_copy_dim")]
    pub copy_dim: usize,
    #[serde(default = "default_copy_max_len")]
    pub copy_max_len: usize,
    /// `0` mantém modo JSON + `llguidance` (padrão); ex.: `64` ativa a Dual-Head ISA + Entity Pointer.
    #[serde(default = "default_isa_ptr_dim")]
    pub isa_ptr_dim: usize,
    /// Quantidade de inteiros `0..isa_num_vocab` representados em 1 passo na cabeça numérica da ISA.
    #[serde(default = "default_isa_num_vocab")]
    pub isa_num_vocab: usize,
    /// `0` mantém FFN densa tradicional; `> 0` ativa `SparseMoeFfn` com N especialistas por camada.
    #[serde(default)]
    pub moe_num_experts: usize,
    /// Quantidade de especialistas ativos por token quando `moe_num_experts > 0`.
    #[serde(default = "default_moe_top_k")]
    pub moe_top_k: usize,
    /// Teto rígido de colunas ativas por especialista (`0` = apenas esparsidade natural `ReLU²`).
    #[serde(default)]
    pub moe_neuron_top_k: usize,
}

/// Sessão de conversa contínua para o RWKV-v7 mantendo o estado matricial O(1) vivo entre turnos.
#[derive(Debug)]
pub struct Rwkv7ChatSession<'a> {
    model: &'a Rwkv7Llm,
    state: Rwkv7State,
    logits_buf: Box<[f32]>,
    rosa: RosaAutomaton,

    rng: ChatRng,
    turn_count: usize,
    total_tokens_seen: usize,
    /// Quando `true`, fecha um bloco `<think></think` vazio logo após `Assistant:`.
    no_think: bool,
    /// `true` se o último token consumido terminou o turno com `\n\n` (já está no estado).
    ends_with_blank_line: bool,
}

impl Rwkv7ChatSession<'_> {
    /// Liga/desliga o modo sem raciocínio (`<think></think` vazio após `Assistant:`).
    pub fn set_no_think(&mut self, no_think: bool) {
        self.no_think = no_think;
    }

    /// Anexa um controle atomico lock-free para a sonda WKV-7 em ponto fixo.
    pub fn set_probe_control(
        &mut self,
        control: Option<std::sync::Arc<std::sync::atomic::AtomicU32>>,
    ) {
        self.state.set_probe_control(control);
    }

    /// Zera o estado recorrente O(1), iniciando uma conversa nova sem recarregar o modelo.
    ///
    /// # Errors
    ///
    /// Retorna [`LlmError::Inference`] se o re-ancoramento inicial falhar.
    pub fn reset(&mut self, system_prompt: Option<&str>) -> Result<(), LlmError> {
        let saved_probe_ctrl = self.state.probe_control();
        let fresh = self.model.start_chat(system_prompt)?;
        self.state = fresh.state;
        self.state.set_probe_control(saved_probe_ctrl);
        self.rosa = fresh.rosa;
        self.turn_count = 0;
        self.ends_with_blank_line = false;
        self.total_tokens_seen = fresh.total_tokens_seen;
        Ok(())
    }

    #[must_use]
    pub fn state_bytes(&self) -> usize {
        self.state.state_bytes()
    }

    #[must_use]
    pub fn total_tokens_seen(&self) -> usize {
        self.total_tokens_seen
    }

    #[must_use]
    pub fn ffn_sparsity_ratio(&self) -> f64 {
        self.state.ffn_sparsity_ratio()
    }

    /// Alimenta apenas o turno atual do usuário no estado vivo e faz streaming da resposta via `on_chunk`.
    ///
    /// # Errors
    ///
    /// Retorna [`LlmError::Inference`] se algum token estiver fora do vocabulário.
    pub fn send_message_streaming<F>(
        &mut self,
        user_message: &str,
        sampling: ChatSamplingConfig,
        on_chunk: F,
    ) -> Result<ChatTurnStats, LlmError>
    where
        F: FnMut(&str),
    {
        self.send_message_streaming_inner(user_message, sampling, on_chunk, None, None, None)
    }

    /// Variante de `send_message_streaming` que emite um `LiveStepSnapshot` por token gerado.
    pub fn send_message_streaming_with_telemetry<F, T>(
        &mut self,
        user_message: &str,
        sampling: ChatSamplingConfig,
        on_chunk: F,
        mut on_telemetry: T,
    ) -> Result<ChatTurnStats, LlmError>
    where
        F: FnMut(&str),
        T: FnMut(LiveStepSnapshot),
    {
        self.send_message_streaming_inner(user_message, sampling, on_chunk, None, None, Some(&mut on_telemetry))
    }

    /// Variante com cancelamento cooperativo (`AtomicBool`) e telemetria ativavel ao vivo.
    pub fn send_message_streaming_controlled<F, T>(
        &mut self,
        user_message: &str,
        sampling: ChatSamplingConfig,
        cancel: Option<&std::sync::atomic::AtomicBool>,
        telemetry_enabled: Option<&std::sync::atomic::AtomicBool>,
        on_chunk: F,
        mut on_telemetry: T,
    ) -> Result<ChatTurnStats, LlmError>
    where
        F: FnMut(&str),
        T: FnMut(LiveStepSnapshot),
    {
        self.send_message_streaming_inner(
            user_message,
            sampling,
            on_chunk,
            cancel,
            telemetry_enabled,
            Some(&mut on_telemetry),
        )
    }

    fn send_message_streaming_inner<F>(
        &mut self,
        user_message: &str,
        sampling: ChatSamplingConfig,
        mut on_chunk: F,
        cancel: Option<&std::sync::atomic::AtomicBool>,
        telemetry_enabled: Option<&std::sync::atomic::AtomicBool>,
        mut on_telemetry: Option<&mut dyn FnMut(LiveStepSnapshot)>,
    ) -> Result<ChatTurnStats, LlmError>
    where
        F: FnMut(&str),
    {
        let max_new_tokens = if sampling.max_new_tokens == 0 {
            usize::MAX
        } else {
            sampling.max_new_tokens
        };

        let cleaned = user_message.trim().replace("\r\n", "\n");
        let think_suffix = if self.no_think { NO_THINK_SUFFIX } else { THINK_SUFFIX };
        // O `\n\n` que encerrou o turno anterior já foi alimentado no estado: não repetir.
        let turn_prefix = if self.turn_count == 0 || self.ends_with_blank_line {
            format!("User: {cleaned}\n\nAssistant:{think_suffix}")
        } else {
            format!("\n\nUser: {cleaned}\n\nAssistant:{think_suffix}")
        };
        self.ends_with_blank_line = false;

        let prompt_ids = self.model.tok_trie.greedy_tokenize(turn_prefix.as_bytes());
        let t0 = Instant::now();
        let d = self.model.cfg.d_model;
        let v = self.model.cfg.vocab_size;

        // Prefill em lotes de 4 via `forward_hidden_chunk4`, deixando o último token pendente
        // para o primeiro passo (permite especulação ROSA já no token 0 da resposta).
        let mut x0 = vec![0.0_f32; d];
        let mut x1 = vec![0.0_f32; d];
        let mut x2 = vec![0.0_f32; d];
        let mut x3 = vec![0.0_f32; d];

        let prefill_n = prompt_ids.len().saturating_sub(1);
        let mut pi = 0_usize;
        while pi + 4 <= prefill_n {
            let chunk = [
                usize::try_from(prompt_ids[pi])
                    .map_err(|_| LlmError::Inference("prompt token id overflow".to_owned()))?,
                usize::try_from(prompt_ids[pi + 1])
                    .map_err(|_| LlmError::Inference("prompt token id overflow".to_owned()))?,
                usize::try_from(prompt_ids[pi + 2])
                    .map_err(|_| LlmError::Inference("prompt token id overflow".to_owned()))?,
                usize::try_from(prompt_ids[pi + 3])
                    .map_err(|_| LlmError::Inference("prompt token id overflow".to_owned()))?,
            ];
            self.model.forward_hidden_chunk4(
                chunk,
                &mut self.state,
                [&mut x0, &mut x1, &mut x2, &mut x3],
            )?;
            pi += 4;
        }
        while pi < prefill_n {
            let id = usize::try_from(prompt_ids[pi])
                .map_err(|_| LlmError::Inference("prompt token id overflow".to_owned()))?;
            self.model.forward_hidden(id, &mut self.state)?;
            pi += 1;
        }
        self.total_tokens_seen = self.total_tokens_seen.saturating_add(prompt_ids.len());

        let mut last_match = self.rosa.extend_tokens(&prompt_ids);
        let mut pending_tok: Option<usize> = match prompt_ids.last() {
            Some(&tok) => Some(
                usize::try_from(tok)
                    .map_err(|_| LlmError::Inference("prompt token id overflow".to_owned()))?,
            ),
            None => None,
        };

        let mut recent: VecDeque<usize> = VecDeque::with_capacity(64);
        const TELEMETRY_TPS_WINDOW: usize = 4;
        let mut telemetry_times: std::collections::VecDeque<std::time::Instant> =
            std::collections::VecDeque::with_capacity(TELEMETRY_TPS_WINDOW + 1);
        telemetry_times.push_back(std::time::Instant::now());
        let mut prev_head_energies: Option<Vec<f32>> = None;
        let mut utf8_buf = Utf8StreamBuffer::default();
        let mut reply_accum = String::with_capacity(256);
        let mut emitted_len = 0_usize;
        let mut stopped_on_marker = false;
        let mut generated_tokens = 0_usize;
        let max_new = max_new_tokens.max(1);

        let mut l0 = vec![0.0_f32; v];
        let mut l1 = vec![0.0_f32; v];
        let mut l2 = vec![0.0_f32; v];
        let mut l3 = vec![0.0_f32; v];
        let mut draft = [0_u32; 3];

        // Emite tokens em streaming segurando apenas o tamanho de `STOP_TURN_MARKER`
        // para permitir respostas multi-parágrafo (com `\n\n`) sem vazar `\n\nUser:`.
        let mut emit_token = |next_id: usize,
                              recent: &mut VecDeque<usize>,
                              utf8_buf: &mut Utf8StreamBuffer,
                              reply_accum: &mut String,
                              emitted_len: &mut usize,
                              generated_tokens: &mut usize,
                              stopped_on_marker: &mut bool|
         -> Result<bool, LlmError> {
            if recent.len() >= 64 {
                recent.pop_front();
            }
            recent.push_back(next_id);
            *generated_tokens = generated_tokens.saturating_add(1);

            let tok_u32 = TokenId::try_from(next_id)
                .map_err(|_| LlmError::Inference("generated token id exceeds u32".to_owned()))?;
            let piece = utf8_buf.push_bytes(self.model.tok_trie.token(tok_u32));
            if !piece.is_empty() {
                reply_accum.push_str(&piece);
                if let Some(stop_pos) = reply_accum.find(STOP_TURN_MARKER) {
                    if stop_pos > *emitted_len {
                        on_chunk(&reply_accum[*emitted_len..stop_pos]);
                        *emitted_len = stop_pos;
                    }
                    *stopped_on_marker = true;
                    return Ok(true);
                }
                let mut safe_end = reply_accum.len().saturating_sub(STOP_TURN_MARKER.len());
                while safe_end > *emitted_len && !reply_accum.is_char_boundary(safe_end) {
                    safe_end -= 1;
                }
                if safe_end > *emitted_len {
                    on_chunk(&reply_accum[*emitted_len..safe_end]);
                    *emitted_len = safe_end;
                }
            }
            Ok(false)
        };

        while generated_tokens < max_new {
            if cancel.is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Relaxed)) {
                break;
            }
            let rem = max_new - generated_tokens;
            let can_spec = pending_tok.is_some()
                && rem >= 4
                && self.rosa.propose_draft(last_match, 3, &mut draft) == 3;

            if !can_spec {
                if let Some(tok_id) = pending_tok.take() {
                    self.model.forward_hidden(tok_id, &mut self.state)?;
                }
                self.model.head.matvec_into(
                    &self.state.scratch.x_out,
                    &mut self.state.scratch.q_input,
                    &mut self.logits_buf,
                );
                let next_id = sample_logits(&mut self.logits_buf, &recent, sampling, &mut self.rng);
                if next_id == self.model.cfg.eos_token_id {
                    break;
                }
                let tok_u32 = TokenId::try_from(next_id).map_err(|_| {
                    LlmError::Inference("generated token id exceeds u32".to_owned())
                })?;
                last_match = self.rosa.push(tok_u32);
                self.total_tokens_seen = self.total_tokens_seen.saturating_add(1);
                let stopped = emit_token(
                    next_id,
                    &mut recent,
                    &mut utf8_buf,
                    &mut reply_accum,
                    &mut emitted_len,
                    &mut generated_tokens,
                    &mut stopped_on_marker,
                )?;
                let telemetry_on = telemetry_enabled
                    .is_none_or(|flag| flag.load(std::sync::atomic::Ordering::Relaxed));
                if let Some(cb) = if telemetry_on { on_telemetry.as_deref_mut() } else { None } {
                    let n_layers = self.model.cfg.n_layers;
                    let n_heads = self.model.cfg.d_model / self.model.cfg.head_dim.max(1);
                    let head_energies = self.state.head_rms_energies(
                        n_layers,
                        n_heads,
                        self.model.cfg.head_dim,
                    );
                    let head_deltas: Vec<f32> = match prev_head_energies.as_ref() {
                        Some(prev) if prev.len() == head_energies.len() => head_energies
                            .iter()
                            .zip(prev.iter())
                            .map(|(&cur, &old)| (cur - old).abs())
                            .collect(),
                        _ => vec![0.0_f32; head_energies.len()],
                    };
                    prev_head_energies = Some(head_energies.clone());
                    let tok_text = TokenId::try_from(next_id)
                        .map(|tid| String::from_utf8_lossy(self.model.tok_trie.token(tid)).into_owned())
                        .unwrap_or_default();
                    let top_tokens = extract_top_tokens(&self.logits_buf, 5, |id| {
                        TokenId::try_from(id)
                            .map(|tid| String::from_utf8_lossy(self.model.tok_trie.token(tid)).into_owned())
                            .unwrap_or_default()
                    });
                    let now = std::time::Instant::now();
                    if telemetry_times
                        .back()
                        .is_some_and(|prev| now.duration_since(*prev).as_secs_f64() > 1.5)
                    {
                        telemetry_times.clear();
                    }
                    telemetry_times.push_back(now);
                    if telemetry_times.len() > TELEMETRY_TPS_WINDOW + 1 {
                        telemetry_times.pop_front();
                    }
                    let win_tokens = telemetry_times.len().saturating_sub(1);
                    let win_dt = telemetry_times
                        .front()
                        .map_or(0.0, |t0| now.duration_since(*t0).as_secs_f64());
                    let instant_tps = if win_tokens > 0 && win_dt > 1e-6 {
                        win_tokens as f64 / win_dt
                    } else {
                        0.0
                    };
                    cb(LiveStepSnapshot {
                        step_index: generated_tokens,
                        token_id: next_id,
                        token_text: tok_text,
                        origin: TokenOrigin::Normal,
                        instant_tps,
                        n_layers,
                        n_heads,
                        head_energies,
                        head_deltas,
                        top_tokens,
                        rosa_tokens: self.rosa.history_len(),
                        rosa_states: self.rosa.state_count(),
                        state_bytes: self.state_bytes(),
                        total_tokens_seen: self.total_tokens_seen,
                        hw_probe: self.state.probe_single_snapshot(),
                    });
                }
                pending_tok = Some(next_id);
                if stopped {
                    break;
                }
                continue;
            }

            // Caminho rápido: ROSA propôs 3 tokens -> valida 4 de uma vez com `chunk4` + `matmul4_into`.
            let cur_tok = pending_tok.take().unwrap_or(0);
            let d_ids = [
                usize::try_from(draft[0])
                    .map_err(|_| LlmError::Inference("draft token overflow".to_owned()))?,
                usize::try_from(draft[1])
                    .map_err(|_| LlmError::Inference("draft token overflow".to_owned()))?,
                usize::try_from(draft[2])
                    .map_err(|_| LlmError::Inference("draft token overflow".to_owned()))?,
            ];
            let backup_state = self.state.clone();

            self.model.forward_hidden_chunk4(
                [cur_tok, d_ids[0], d_ids[1], d_ids[2]],
                &mut self.state,
                [&mut x0, &mut x1, &mut x2, &mut x3],
            )?;
            self.model.project_hidden_chunk4_into(
                [&x0, &x1, &x2, &x3],
                [&mut l0, &mut l1, &mut l2, &mut l3],
            )?;

            let logits_arr = [
                l0.as_mut_slice(),
                l1.as_mut_slice(),
                l2.as_mut_slice(),
                l3.as_mut_slice(),
            ];
            let mut accepted_prefix: Vec<usize> = Vec::with_capacity(4);
            let mut stop_now = false;
            let mut full_accept = true;

            for step in 0..4_usize {
                let pred = sample_logits(logits_arr[step], &recent, sampling, &mut self.rng);
                if pred == self.model.cfg.eos_token_id {
                    full_accept = false;
                    stop_now = true;
                    break;
                }
                let pred_u32 = TokenId::try_from(pred).map_err(|_| {
                    LlmError::Inference("generated token id exceeds u32".to_owned())
                })?;
                last_match = self.rosa.push(pred_u32);
                self.total_tokens_seen = self.total_tokens_seen.saturating_add(1);
                if cancel.is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Relaxed)) {
                    break;
                }
                let hit_stop = emit_token(
                    pred,
                    &mut recent,
                    &mut utf8_buf,
                    &mut reply_accum,
                    &mut emitted_len,
                    &mut generated_tokens,
                    &mut stopped_on_marker,
                )?;
                let telemetry_on = telemetry_enabled
                    .is_none_or(|flag| flag.load(std::sync::atomic::Ordering::Relaxed));
                if let Some(cb) = if telemetry_on { on_telemetry.as_deref_mut() } else { None } {
                    let n_layers = self.model.cfg.n_layers;
                    let n_heads = self.model.cfg.d_model / self.model.cfg.head_dim.max(1);
                    let head_energies = self.state.head_rms_energies(
                        n_layers,
                        n_heads,
                        self.model.cfg.head_dim,
                    );
                    let head_deltas: Vec<f32> = match prev_head_energies.as_ref() {
                        Some(prev) if prev.len() == head_energies.len() => head_energies
                            .iter()
                            .zip(prev.iter())
                            .map(|(&cur, &old)| (cur - old).abs())
                            .collect(),
                        _ => vec![0.0_f32; head_energies.len()],
                    };
                    prev_head_energies = Some(head_energies.clone());
                    let tok_text = TokenId::try_from(pred)
                        .map(|tid| String::from_utf8_lossy(self.model.tok_trie.token(tid)).into_owned())
                        .unwrap_or_default();
                    let top_tokens = extract_top_tokens(&self.logits_buf, 5, |id| {
                        TokenId::try_from(id)
                            .map(|tid| String::from_utf8_lossy(self.model.tok_trie.token(tid)).into_owned())
                            .unwrap_or_default()
                    });
                    let now = std::time::Instant::now();
                    if telemetry_times
                        .back()
                        .is_some_and(|prev| now.duration_since(*prev).as_secs_f64() > 1.5)
                    {
                        telemetry_times.clear();
                    }
                    telemetry_times.push_back(now);
                    if telemetry_times.len() > TELEMETRY_TPS_WINDOW + 1 {
                        telemetry_times.pop_front();
                    }
                    let win_tokens = telemetry_times.len().saturating_sub(1);
                    let win_dt = telemetry_times
                        .front()
                        .map_or(0.0, |t0| now.duration_since(*t0).as_secs_f64());
                    let instant_tps = if win_tokens > 0 && win_dt > 1e-6 {
                        win_tokens as f64 / win_dt
                    } else {
                        0.0
                    };
                    cb(LiveStepSnapshot {
                        step_index: generated_tokens,
                        token_id: pred,
                        token_text: tok_text,
                        origin: TokenOrigin::RosaSpeculative,
                        instant_tps,
                        n_layers,
                        n_heads,
                        head_energies,
                        head_deltas,
                        top_tokens,
                        rosa_tokens: self.rosa.history_len(),
                        rosa_states: self.rosa.state_count(),
                        state_bytes: self.state_bytes(),
                        total_tokens_seen: self.total_tokens_seen,
                        hw_probe: self.state.probe_chunk4_snapshot(step),
                    });
                }
                accepted_prefix.push(pred);

                if hit_stop {
                    full_accept = false;
                    stop_now = true;
                    break;
                }
                if step < 3 && pred != d_ids[step] {
                    full_accept = false;
                    break;
                }
            }

            if full_accept {
                // Todos os 3 rascunhos bateram: estado já inclui cur_tok, d0, d1, d2; só falta o 4º bônus.
                pending_tok = accepted_prefix.last().copied();
            } else {
                // Rollback exato para o ponto onde divergiu (ou onde parou em EOS/`\n\n`).
                self.state = backup_state;
                self.model.forward_hidden(cur_tok, &mut self.state)?;
                if stop_now {
                    for &tok_id in &accepted_prefix {
                        self.model.forward_hidden(tok_id, &mut self.state)?;
                    }
                    break;
                }
                if let Some((&last_tok, init)) = accepted_prefix.split_last() {
                    for &tok_id in init {
                        self.model.forward_hidden(tok_id, &mut self.state)?;
                    }
                    pending_tok = Some(last_tok);
                }
            }
        }

        // Garante que o último token gerado foi alimentado no estado para manter coerência entre turnos.
        if let Some(tok_id) = pending_tok.take() {
            self.model.forward_hidden(tok_id, &mut self.state)?;
        }

        let tail = utf8_buf.flush_lossy();
        if !stopped_on_marker {
            if !tail.is_empty() {
                reply_accum.push_str(&tail);
            }
            let safe_end = reply_accum
                .find(STOP_TURN_MARKER)
                .unwrap_or(reply_accum.len());
            if safe_end > emitted_len {
                on_chunk(&reply_accum[emitted_len..safe_end]);
            }
        }

        self.turn_count = self.turn_count.saturating_add(1);

        Ok(ChatTurnStats {
            prompt_tokens: prompt_ids.len(),
            generated_tokens,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1_000.0,
            state_bytes: self.state.state_bytes(),
            ffn_sparsity_ratio: Some(self.state.ffn_sparsity_ratio()),
        })
    }
}

#[derive(Debug, Clone)]
struct IsaHeadWeights {
    d_model: usize,
    ptr_dim: usize,
    num_vocab: usize,
    /// `[9, d_model]` — embeddings de entrada para `Op::ALL[0..9]`.
    op_emb: Box<[f32]>,
    /// `[9, d_model]` — cabeça linear de classificação de operação.
    op_head: Box<[f32]>,
    /// `[num_vocab, d_model]` — embeddings de entrada para `%0..%num_vocab`.
    num_emb: Box<[f32]>,
    /// `[num_vocab, d_model]` — cabeça linear para argumentos numéricos (`limit`, `max_hops`).
    num_head: Box<[f32]>,
    /// `[3, d_model]` — embeddings de controle (`END`, `LIT_OPEN`, `LIT_CLOSE`).
    ctl_emb: Box<[f32]>,
    /// `[3, d_model]` — cabeça linear de controle (`END`, `LIT_OPEN`, `LIT_CLOSE`).
    ctl_head: Box<[f32]>,
    /// `[ptr_dim, d_model]` — projeção Query de ponteiro de entidade.
    ptr_q: Box<[f32]>,
    /// `[ptr_dim, d_model]` — projeção Key sobre `e_s` pooled de cada entidade.
    ptr_k: Box<[f32]>,
    /// `[d_model, ptr_dim]` — projeta `K_s` de volta para `d_model` na realimentação do estado.
    ptr_in: Box<[f32]>,
    /// `[d_model]` — vetor de tag somado a `ptr_in * K_s` antes de `forward_hidden_vec`.
    ptr_tag: Box<[f32]>,
}

impl IsaHeadWeights {
    fn load(
        st: &SafeTensors<'_>,
        d_model: usize,
        ptr_dim: usize,
        num_vocab: usize,
    ) -> Result<Self, LlmError> {
        Ok(Self {
            d_model,
            ptr_dim,
            num_vocab,
            op_emb: read_f32_boxed(st, "isa.op_emb.weight", &[ISA_OP_COUNT, d_model])?,
            op_head: read_f32_boxed(st, "isa.op_head.weight", &[ISA_OP_COUNT, d_model])?,
            num_emb: read_f32_boxed(st, "isa.num_emb.weight", &[num_vocab, d_model])?,
            num_head: read_f32_boxed(st, "isa.num_head.weight", &[num_vocab, d_model])?,
            ctl_emb: read_f32_boxed(st, "isa.ctl_emb.weight", &[ISA_CTL_COUNT, d_model])?,
            ctl_head: read_f32_boxed(st, "isa.ctl_head.weight", &[ISA_CTL_COUNT, d_model])?,
            ptr_q: read_f32_boxed(st, "isa.ptr_q.weight", &[ptr_dim, d_model])?,
            ptr_k: read_f32_boxed(st, "isa.ptr_k.weight", &[ptr_dim, d_model])?,
            ptr_in: read_f32_boxed(st, "isa.ptr_in.weight", &[d_model, ptr_dim])?,
            ptr_tag: read_f32_boxed(st, "isa.ptr_tag", &[d_model])?,
        })
    }

    fn weight_bytes(&self) -> usize {
        (self.op_emb.len()
            + self.op_head.len()
            + self.num_emb.len()
            + self.num_head.len()
            + self.ctl_emb.len()
            + self.ctl_head.len()
            + self.ptr_q.len()
            + self.ptr_k.len()
            + self.ptr_in.len()
            + self.ptr_tag.len())
            * std::mem::size_of::<f32>()
    }

    #[inline]
    fn dot_row(mat: &[f32], row: usize, cols: usize, x: &[f32]) -> f32 {
        let slice = &mat[row * cols..(row + 1) * cols];
        let mut acc = 0.0_f32;
        for (&w, &v) in slice.iter().zip(x.iter()) {
            acc += w * v;
        }
        acc
    }

    fn argmax_rows(mat: &[f32], rows: usize, cols: usize, x: &[f32]) -> usize {
        let mut best_idx = 0_usize;
        let mut best_val = f32::NEG_INFINITY;
        for r in 0..rows {
            let s = Self::dot_row(mat, r, cols, x);
            if s > best_val {
                best_val = s;
                best_idx = r;
            }
        }
        best_idx
    }

    fn project_ptr_k(&self, pooled_hidden: &[f32]) -> Box<[f32]> {
        let mut k = vec![0.0_f32; self.ptr_dim];
        for (r, dst) in k.iter_mut().enumerate() {
            *dst = Self::dot_row(&self.ptr_k, r, self.d_model, pooled_hidden);
        }
        k.into_boxed_slice()
    }

    fn project_ptr_q(&self, h: &[f32], out: &mut [f32]) {
        for (r, dst) in out.iter_mut().enumerate().take(self.ptr_dim) {
            *dst = Self::dot_row(&self.ptr_q, r, self.d_model, h);
        }
    }

    fn build_ptr_feedback(&self, ptr_key: &[f32], out_emb: &mut [f32]) {
        for r in 0..self.d_model {
            out_emb[r] = self.ptr_tag[r] + Self::dot_row(&self.ptr_in, r, self.ptr_dim, ptr_key);
        }
    }
}

#[derive(Debug, Clone)]
struct LayerNormWeights {
    weight: Box<[f32]>,
    bias: Box<[f32]>,
}

/// Tabela de embeddings com suporte a F32 ou I8 por linha (economiza ~150 MiB no RWKV-7 0.1B).
#[derive(Debug, Clone)]
enum EmbeddingTable {
    F32 {
        data: WeightBuf<f32>,
        d_model: usize,
    },
    I8 {
        data: WeightBuf<i8>,
        scales: WeightBuf<f32>,
        d_model: usize,
    },
}

impl EmbeddingTable {
    fn load(st: &SafeTensors<'_>, vocab_size: usize, d_model: usize) -> Result<Self, LlmError> {
        let q_name = "emb.weight.q";
        let s_name = "emb.weight.scale";
        if let (Ok(q_view), Ok(s_view)) = (st.tensor(q_name), st.tensor(s_name)) {
            if q_view.dtype() != Dtype::I8 || q_view.shape() != [vocab_size, d_model] {
                return Err(LlmError::ModelLoad(format!(
                    "invalid '{q_name}' dtype {:?} or shape {:?}",
                    q_view.dtype(),
                    q_view.shape()
                )));
            }
            if s_view.dtype() != Dtype::F32 || s_view.shape() != [vocab_size] {
                return Err(LlmError::ModelLoad(format!(
                    "invalid '{s_name}' dtype {:?} or shape {:?}",
                    s_view.dtype(),
                    s_view.shape()
                )));
            }
            let data: Box<[i8]> = q_view
                .data()
                .iter()
                .map(|&b| i8::from_ne_bytes([b]))
                .collect::<Vec<i8>>()
                .into_boxed_slice();
            let scales: Box<[f32]> = s_view
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect();
            return Ok(Self::I8 {
                data: WeightBuf::Owned(data),
                scales: WeightBuf::Owned(scales),
                d_model,
            });
        }

        let data = read_f32_boxed(st, "emb.weight", &[vocab_size, d_model])?;
        Ok(Self::F32 {
            data: WeightBuf::Owned(data),
            d_model,
        })
    }

    fn lookup_into(&self, token_id: usize, out: &mut [f32]) -> Result<(), LlmError> {
        match self {
            Self::F32 { data, d_model } => {
                let start = token_id
                    .checked_mul(*d_model)
                    .ok_or_else(|| LlmError::Inference("embedding offset overflow".to_owned()))?;
                let end = start
                    .checked_add(*d_model)
                    .ok_or_else(|| LlmError::Inference("embedding end overflow".to_owned()))?;
                let slice = data.get(start..end).ok_or_else(|| {
                    LlmError::Inference(format!("token id {token_id} out of embedding range"))
                })?;
                out.copy_from_slice(slice);
                Ok(())
            }
            Self::I8 {
                data,
                scales,
                d_model,
            } => {
                let scale = *scales.get(token_id).ok_or_else(|| {
                    LlmError::Inference(format!("token id {token_id} out of embedding range"))
                })?;
                let start = token_id
                    .checked_mul(*d_model)
                    .ok_or_else(|| LlmError::Inference("embedding offset overflow".to_owned()))?;
                let end = start
                    .checked_add(*d_model)
                    .ok_or_else(|| LlmError::Inference("embedding end overflow".to_owned()))?;
                let slice = data.get(start..end).ok_or_else(|| {
                    LlmError::Inference(format!("token id {token_id} out of embedding range"))
                })?;
                for (dst, &q) in out.iter_mut().zip(slice.iter()) {
                    *dst = f32::from(q) * scale;
                }
                Ok(())
            }
        }
    }

    fn bytes(&self) -> usize {
        match self {
            Self::F32 { data, .. } => data.len() * std::mem::size_of::<f32>(),
            Self::I8 { data, scales, .. } => data.len() + scales.len() * std::mem::size_of::<f32>(),
        }
    }
}

/// Matriz W8 armazenada por **colunas** (`[in_dim, out_dim]`) para pular fisicamente
/// toda coluna zerada pelo `ReLU²` no Channel-Mixing do RWKV-7 (sem tocar na RAM!).
#[derive(Debug, Clone)]
pub struct SparseColQuantizedMatrix {
    in_dim: usize,
    out_dim: usize,
    cols_q: WeightBuf<i8>,
    col_scales: WeightBuf<f32>,
}

impl SparseColQuantizedMatrix {
    /// Constrói o layout column-major W8 a partir de um tensor row-major F32 `[out_dim, in_dim]`.
    ///
    /// # Errors
    ///
    /// Retorna [`LlmError::InvalidConfig`] se o tamanho do buffer não corresponder a `out_dim * in_dim`.
    pub fn from_row_major_f32(
        row_major: &[f32],
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Self, LlmError> {
        let expected = out_dim
            .checked_mul(in_dim)
            .ok_or(LlmError::InvalidConfig("matrix dimensions overflow"))?;
        if row_major.len() != expected {
            return Err(LlmError::InvalidConfig(
                "row-major matrix buffer length mismatch",
            ));
        }

        let mut cols_q = vec![0_i8; expected];
        let mut col_scales = vec![0.0_f32; in_dim];

        for col in 0..in_dim {
            let mut max_abs = 0.0_f32;
            for row in 0..out_dim {
                max_abs = max_abs.max(row_major[row * in_dim + col].abs());
            }
            let scale = max_abs / 127.0;
            col_scales[col] = scale;
            if scale > 0.0 {
                let inv = 1.0 / scale;
                let dst = &mut cols_q[col * out_dim..(col + 1) * out_dim];
                for row in 0..out_dim {
                    dst[row] = (row_major[row * in_dim + col] * inv)
                        .round()
                        .clamp(-127.0, 127.0) as i8;
                }
            }
        }

        Ok(Self {
            in_dim,
            out_dim,
            cols_q: WeightBuf::from(cols_q.into_boxed_slice()),
            col_scales: WeightBuf::from(col_scales.into_boxed_slice()),
        })
    }

    pub(crate) fn load_from_safetensors(
        st: &SafeTensors<'_>,
        name: &str,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Self, LlmError> {
        let q_name = format!("{name}.q");
        let s_name = format!("{name}.scale");
        if let (Ok(q_view), Ok(s_view)) = (st.tensor(&q_name), st.tensor(&s_name)) {
            if q_view.dtype() != Dtype::I8 || q_view.shape() != [out_dim, in_dim] {
                return Err(LlmError::ModelLoad(format!(
                    "invalid '{q_name}' dtype {:?} or shape {:?}",
                    q_view.dtype(),
                    q_view.shape()
                )));
            }
            if s_view.dtype() != Dtype::F32 || s_view.shape() != [out_dim] {
                return Err(LlmError::ModelLoad(format!(
                    "invalid '{s_name}' dtype {:?} or shape {:?}",
                    s_view.dtype(),
                    s_view.shape()
                )));
            }
            let mut row_scales = Vec::with_capacity(out_dim);
            for &chunk in s_view.data().as_chunks::<4>().0 {
                row_scales.push(f32::from_le_bytes(chunk));
            }
            let q_bytes = q_view.data();
            let mut dense = vec![0.0_f32; out_dim * in_dim];
            for (row, &sc) in row_scales.iter().enumerate().take(out_dim) {
                let base = row * in_dim;
                for col in 0..in_dim {
                    let q = i8::from_ne_bytes([q_bytes[base + col]]);
                    dense[base + col] = f32::from(q) * sc;
                }
            }
            return Self::from_row_major_f32(&dense, out_dim, in_dim);
        }

        let dense = read_f32_boxed(st, name, &[out_dim, in_dim])?;
        Self::from_row_major_f32(&dense, out_dim, in_dim)
    }

    /// Acumula `out += W * act` lendo da RAM **apenas** colunas com `act[col] > 0.0`.
    /// Retorna quantas colunas ativas foram lidas.
    pub fn accumulate_sparse(&self, act: &[f32], out: &mut [f32]) -> usize {
        self.accumulate_sparse_scaled(act, 1.0, out)
    }

    /// Acumula `out += (scale * W) * act` fundindo o peso do roteador MoE no fator de coluna,
    /// sem tocar na RAM para colunas zeradas (`act[col] <= 0.0`).
    pub fn accumulate_sparse_scaled(&self, act: &[f32], scale: f32, out: &mut [f32]) -> usize {
        debug_assert_eq!(act.len(), self.in_dim);
        debug_assert_eq!(out.len(), self.out_dim);

        if scale == 0.0 || !scale.is_finite() {
            return 0;
        }

        let mut active_cols: usize = 0;
        let out_dim = self.out_dim;

        for (col, &a) in act.iter().enumerate() {
            if a <= 0.0 {
                continue;
            }
            let factor = a * scale * self.col_scales[col];
            if factor == 0.0 {
                continue;
            }
            active_cols += 1;
            let col_slice = &self.cols_q[col * out_dim..(col + 1) * out_dim];
            for (dst, &q) in out.iter_mut().zip(col_slice.iter()) {
                *dst += f32::from(q) * factor;
            }
        }

        active_cols
    }

    /// Aplica `ReLU²` em `pre_act` (colunas `col_start..col_start + pre_act.len()`)
    /// e acumula `out += W[:, col] * ReLU²(pre_act[i])` sem ler colunas zeradas.
    /// Retorna quantas colunas ativas foram lidas.
    pub fn accumulate_sparse_relu2_range(
        &self,
        col_start: usize,
        pre_act: &[f32],
        out: &mut [f32],
    ) -> usize {
        debug_assert!(col_start + pre_act.len() <= self.in_dim);
        debug_assert_eq!(out.len(), self.out_dim);

        let mut active_cols = 0_usize;
        let out_dim = self.out_dim;

        for (offset, &raw) in pre_act.iter().enumerate() {
            if raw <= 0.0 {
                continue;
            }
            let col = col_start + offset;
            let factor = (raw * raw) * self.col_scales[col];
            if factor == 0.0 {
                continue;
            }
            active_cols += 1;
            let col_slice = &self.cols_q[col * out_dim..(col + 1) * out_dim];
            axpy_i8_1(col_slice, factor, out);
        }

        active_cols
    }

    /// Aplica `ReLU²` apenas nas colunas selecionadas em `cols` (saída esparsa de `cm.key`)
    /// e acumula `out += W[:, col] * ReLU²(pre_acts[i])`. Retorna quantas colunas ficaram ativas.
    pub fn accumulate_sparse_relu2_selected(
        &self,
        cols: &[usize],
        pre_acts: &[f32],
        out: &mut [f32],
    ) -> usize {
        debug_assert_eq!(cols.len(), pre_acts.len());
        debug_assert_eq!(out.len(), self.out_dim);

        let mut active_cols = 0_usize;
        let out_dim = self.out_dim;

        for (&col, &raw) in cols.iter().zip(pre_acts.iter()) {
            if raw <= 0.0 {
                continue;
            }
            let factor = (raw * raw) * self.col_scales[col];
            if factor == 0.0 {
                continue;
            }
            active_cols += 1;
            let col_slice = &self.cols_q[col * out_dim..(col + 1) * out_dim];
            axpy_i8_1(col_slice, factor, out);
        }

        active_cols
    }

    /// Versão em lote de 4 tokens: lê cada coluna `cols_q[col]` **1 única vez** mesmo quando
    /// 2, 3 ou 4 tokens do bloco ativam o mesmo neurônio.
    /// Retorna `(total_activations, unique_cols_read)`.
    pub fn accumulate_sparse_relu2_range_x4(
        &self,
        col_start: usize,
        pre_acts: [&[f32]; 4],
        outs: [&mut [f32]; 4],
    ) -> (usize, usize) {
        let len = pre_acts[0].len();
        debug_assert!(pre_acts.iter().all(|a| a.len() == len));
        debug_assert!(col_start + len <= self.in_dim);
        debug_assert!(outs.iter().all(|o| o.len() == self.out_dim));

        let [a0, a1, a2, a3] = pre_acts;
        let [o0, o1, o2, o3] = outs;
        let out_dim = self.out_dim;
        let mut total_active = 0_usize;
        let mut unique_cols = 0_usize;

        for (offset, (((&r0, &r1), &r2), &r3)) in a0
            .iter()
            .zip(a1.iter())
            .zip(a2.iter())
            .zip(a3.iter())
            .enumerate()
        {
            if r0 <= 0.0 && r1 <= 0.0 && r2 <= 0.0 && r3 <= 0.0 {
                continue;
            }

            let col = col_start + offset;
            let scale = self.col_scales[col];
            if scale == 0.0 {
                continue;
            }

            let f0 = if r0 > 0.0 { (r0 * r0) * scale } else { 0.0 };
            let f1 = if r1 > 0.0 { (r1 * r1) * scale } else { 0.0 };
            let f2 = if r2 > 0.0 { (r2 * r2) * scale } else { 0.0 };
            let f3 = if r3 > 0.0 { (r3 * r3) * scale } else { 0.0 };

            let m0 = f0 > 0.0;
            let m1 = f1 > 0.0;
            let m2 = f2 > 0.0;
            let m3 = f3 > 0.0;
            let count = usize::from(m0) + usize::from(m1) + usize::from(m2) + usize::from(m3);
            if count == 0 {
                continue;
            }

            total_active += count;
            unique_cols += 1;
            let col_slice = &self.cols_q[col * out_dim..(col + 1) * out_dim];

            match (m0, m1, m2, m3) {
                (false, false, false, false) => {}
                (true, false, false, false) => axpy_i8_1(col_slice, f0, o0),
                (false, true, false, false) => axpy_i8_1(col_slice, f1, o1),
                (false, false, true, false) => axpy_i8_1(col_slice, f2, o2),
                (false, false, false, true) => axpy_i8_1(col_slice, f3, o3),
                (true, true, false, false) => axpy_i8_2(col_slice, [f0, f1], [o0, o1]),
                (true, false, true, false) => axpy_i8_2(col_slice, [f0, f2], [o0, o2]),
                (true, false, false, true) => axpy_i8_2(col_slice, [f0, f3], [o0, o3]),
                (false, true, true, false) => axpy_i8_2(col_slice, [f1, f2], [o1, o2]),
                (false, true, false, true) => axpy_i8_2(col_slice, [f1, f3], [o1, o3]),
                (false, false, true, true) => axpy_i8_2(col_slice, [f2, f3], [o2, o3]),
                (true, true, true, false) => axpy_i8_3(col_slice, [f0, f1, f2], [o0, o1, o2]),
                (true, true, false, true) => axpy_i8_3(col_slice, [f0, f1, f3], [o0, o1, o3]),
                (true, false, true, true) => axpy_i8_3(col_slice, [f0, f2, f3], [o0, o2, o3]),
                (false, true, true, true) => axpy_i8_3(col_slice, [f1, f2, f3], [o1, o2, o3]),
                (true, true, true, true) => {
                    axpy_i8_4(col_slice, [f0, f1, f2, f3], [o0, o1, o2, o3])
                }
            }
        }

        (total_active, unique_cols)
    }

    #[must_use]
    pub const fn in_dim(&self) -> usize {
        self.in_dim
    }

    #[must_use]
    pub const fn out_dim(&self) -> usize {
        self.out_dim
    }

    /// Bytes físicos lidos da RAM por coluna ativa (`out_dim` bytes W8 + 1 escala `f32`).
    #[must_use]
    pub const fn col_stride_bytes(&self) -> usize {
        self.out_dim + std::mem::size_of::<f32>()
    }

    #[must_use]
    pub fn weight_bytes(&self) -> usize {
        self.cols_q.len() + self.col_scales.len() * std::mem::size_of::<f32>()
    }

    fn write_to_nsq4<'a>(&'a self, name: &str, writer: &mut Nsq4Writer<'a>) {
        writer.push_sparse_col_w8(
            name,
            self.out_dim,
            self.in_dim,
            &self.cols_q,
            &self.col_scales,
        );
    }

    fn load_from_nsq4(
        archive: &Nsq4Archive,
        name: &str,
        expected_out: usize,
        expected_in: usize,
    ) -> Result<Self, LlmError> {
        let e = archive.entry(name)?;
        if e.kind != Nsq4TensorKind::SparseColW8
            || e.out_dim != expected_out
            || e.in_dim != expected_in
        {
            return Err(LlmError::ModelLoad(format!(
                "nsq4 sparse col '{name}' mismatch: kind={:?} [{}, {}] != [{expected_out}, {expected_in}]",
                e.kind, e.out_dim, e.in_dim
            )));
        }
        Ok(Self {
            out_dim: e.out_dim,
            in_dim: e.in_dim,
            cols_q: archive.map_buf(e.data_offset, e.data_bytes)?,
            col_scales: archive.map_buf(e.scales_offset, e.scales_bytes)?,
        })
    }
}

#[inline]
fn axpy_i8_1(col: &[i8], factor: f32, out: &mut [f32]) {
    for (dst, &q) in out.iter_mut().zip(col.iter()) {
        *dst += f32::from(q) * factor;
    }
}

#[inline]
fn axpy_i8_2(col: &[i8], factors: [f32; 2], outs: [&mut [f32]; 2]) {
    let [f0, f1] = factors;
    let [o0, o1] = outs;
    for ((d0, d1), &q) in o0.iter_mut().zip(o1.iter_mut()).zip(col.iter()) {
        let qf = f32::from(q);
        *d0 += qf * f0;
        *d1 += qf * f1;
    }
}

#[inline]
fn axpy_i8_3(col: &[i8], factors: [f32; 3], outs: [&mut [f32]; 3]) {
    let [f0, f1, f2] = factors;
    let [o0, o1, o2] = outs;
    for (((d0, d1), d2), &q) in o0
        .iter_mut()
        .zip(o1.iter_mut())
        .zip(o2.iter_mut())
        .zip(col.iter())
    {
        let qf = f32::from(q);
        *d0 += qf * f0;
        *d1 += qf * f1;
        *d2 += qf * f2;
    }
}

#[inline]
fn axpy_i8_4(col: &[i8], factors: [f32; 4], outs: [&mut [f32]; 4]) {
    let [f0, f1, f2, f3] = factors;
    let [o0, o1, o2, o3] = outs;
    for ((((d0, d1), d2), d3), &q) in o0
        .iter_mut()
        .zip(o1.iter_mut())
        .zip(o2.iter_mut())
        .zip(o3.iter_mut())
        .zip(col.iter())
    {
        let qf = f32::from(q);
        *d0 += qf * f0;
        *d1 += qf * f1;
        *d2 += qf * f2;
        *d3 += qf * f3;
    }
}

#[derive(Debug, Clone)]
struct ValueResidualWeights {
    v0: Box<[f32]>,
    v1: QuantizedMatrix,
    v2: QuantizedMatrix,
    lora_dim: usize,
}

#[derive(Debug, Clone)]
struct Rwkv7TimeMixingWeights {
    x_r: Box<[f32]>,
    x_w: Box<[f32]>,
    x_k: Box<[f32]>,
    x_v: Box<[f32]>,
    x_a: Box<[f32]>,
    x_g: Box<[f32]>,
    receptance: QuantizedMatrix,
    key: QuantizedMatrix,
    value: QuantizedMatrix,
    output: QuantizedMatrix,
    w0: Box<[f32]>,
    w1: QuantizedMatrix,
    w2: QuantizedMatrix,
    a0: Box<[f32]>,
    a1: QuantizedMatrix,
    a2: QuantizedMatrix,
    v_res: Option<ValueResidualWeights>,
    g1: QuantizedMatrix,
    g2: QuantizedMatrix,
    k_k: Box<[f32]>,
    k_a: Box<[f32]>,
    r_k: Box<[f32]>,
    ln_x: LayerNormWeights,
}

impl Rwkv7TimeMixingWeights {
    fn weight_bytes(&self) -> usize {
        let v_bytes = self
            .v_res
            .as_ref()
            .map_or(0, |vr| vr.v1.weight_bytes() + vr.v2.weight_bytes());
        self.receptance.weight_bytes()
            + self.key.weight_bytes()
            + self.value.weight_bytes()
            + self.output.weight_bytes()
            + self.w1.weight_bytes()
            + self.w2.weight_bytes()
            + self.a1.weight_bytes()
            + self.a2.weight_bytes()
            + self.g1.weight_bytes()
            + self.g2.weight_bytes()
            + v_bytes
    }
}

#[derive(Debug, Clone)]
enum ChannelMixingFfn {
    Dense {
        key: QuantizedMatrix,
        value: SparseColQuantizedMatrix,
    },
    SparseMoe(SparseMoeFfn),
}

#[derive(Debug, Clone)]
struct Rwkv7ChannelMixingWeights {
    x_k: Box<[f32]>,
    ffn: ChannelMixingFfn,
}

impl Rwkv7ChannelMixingWeights {
    fn weight_bytes(&self) -> usize {
        match &self.ffn {
            ChannelMixingFfn::Dense {
                key,
                value,
            } => {
                key.weight_bytes() + value.weight_bytes()
            }
            ChannelMixingFfn::SparseMoe(moe) => moe.weight_bytes(),
        }
    }
}

#[derive(Debug, Clone)]
struct Rwkv7BlockWeights {
    ln1: LayerNormWeights,
    tm: Rwkv7TimeMixingWeights,
    ln2: LayerNormWeights,
    cm: Rwkv7ChannelMixingWeights,
}

impl Rwkv7BlockWeights {
    fn weight_bytes(&self) -> usize {
        self.tm.weight_bytes() + self.cm.weight_bytes()
    }
}

#[derive(Debug, Clone)]
struct Rwkv7LayerState {
    prev_x_tm: Box<[f32]>,
    prev_x_cm: Box<[f32]>,
    state_mat: Box<[f32]>,
}

impl Rwkv7LayerState {
    fn new(d_model: usize, n_heads: usize, head_dim: usize) -> Self {
        Self {
            prev_x_tm: vec![0.0; d_model].into_boxed_slice(),
            prev_x_cm: vec![0.0; d_model].into_boxed_slice(),
            state_mat: vec![0.0; n_heads * head_dim * head_dim].into_boxed_slice(),
        }
    }
}

#[derive(Debug, Clone)]
struct Rwkv7Scratch {
    x_emb: Box<[f32]>,
    x: Box<[f32]>,
    x_ln: Box<[f32]>,
    x_out: Box<[f32]>,
    v_first: Box<[f32]>,
    dx: Box<[f32]>,
    x_shift: Box<[f32]>,
    r: Box<[f32]>,
    k: Box<[f32]>,
    v: Box<[f32]>,
    w_logit: Box<[f32]>,
    a_vec: Box<[f32]>,
    g_vec: Box<[f32]>,
    lora_buf: Box<[f32]>,
    kk_head: Box<[f32]>,
    k_hat_head: Box<[f32]>,
    w_decay_head: Box<[f32]>,
    ak_head: Box<[f32]>,
    y_head: Box<[f32]>,
    rwkv: Box<[f32]>,
    tm_out: Box<[f32]>,
    cm_k: Box<[f32]>,
    q_input: Box<[i8]>,
    moe: Option<SparseMoeScratch>,
    chunk4: Option<Box<Rwkv7Chunk4Scratch>>,
    cm_chunk_rows: usize,
    cm_partials: Box<[Box<[f32]>]>,
    prep_r: PreparedInput,
    prep_k: PreparedInput,
    prep_v: PreparedInput,
    x_shift_wa: Box<[f32]>,
    x_shift_g: Box<[f32]>,
    q_wa: Box<[i8]>,
    q_g: Box<[i8]>,
    q_v: Box<[i8]>,
    lora_g: Box<[f32]>,
    lora_v: Box<[f32]>,
}

impl Rwkv7Scratch {
    fn new(cfg: &Rwkv7Config) -> Self {
        let d = cfg.d_model;
        let max_lora = cfg
            .decay_lora_dim
            .max(cfg.a_lora_dim)
            .max(cfg.v_lora_dim)
            .max(cfg.gate_lora_dim)
            .max(1);
        let max_in = d.max(cfg.ffn_dim).max(max_lora);
        let hd = cfg.head_dim;

        let moe = if cfg.moe_num_experts > 0 {
            Some(SparseMoeScratch::new(cfg.moe_num_experts, cfg.ffn_dim))
        } else {
            None
        };

        let cm_chunk_rows = fused_cm_chunk_rows(cfg.ffn_dim);
        let cm_n_chunks = cfg.ffn_dim.div_ceil(cm_chunk_rows).max(1);
        let cm_partials: Box<[Box<[f32]>]> = (0..cm_n_chunks)
            .map(|_| vec![0.0_f32; d].into_boxed_slice())
            .collect();

        Self {
            x_emb: vec![0.0; d].into_boxed_slice(),
            x: vec![0.0; d].into_boxed_slice(),
            x_ln: vec![0.0; d].into_boxed_slice(),
            x_out: vec![0.0; d].into_boxed_slice(),
            v_first: vec![0.0; d].into_boxed_slice(),
            dx: vec![0.0; d].into_boxed_slice(),
            x_shift: vec![0.0; d].into_boxed_slice(),
            r: vec![0.0; d].into_boxed_slice(),
            k: vec![0.0; d].into_boxed_slice(),
            v: vec![0.0; d].into_boxed_slice(),
            w_logit: vec![0.0; d].into_boxed_slice(),
            a_vec: vec![0.0; d].into_boxed_slice(),
            g_vec: vec![0.0; d].into_boxed_slice(),
            lora_buf: vec![0.0; max_lora].into_boxed_slice(),
            kk_head: vec![0.0; hd].into_boxed_slice(),
            k_hat_head: vec![0.0; hd].into_boxed_slice(),
            w_decay_head: vec![0.0; hd].into_boxed_slice(),
            ak_head: vec![0.0; hd].into_boxed_slice(),
            y_head: vec![0.0; hd].into_boxed_slice(),
            rwkv: vec![0.0; d].into_boxed_slice(),
            tm_out: vec![0.0; d].into_boxed_slice(),
            cm_k: vec![0.0; cfg.ffn_dim].into_boxed_slice(),
            q_input: vec![0_i8; max_in].into_boxed_slice(),
            moe,
            chunk4: None,
            cm_chunk_rows,
            cm_partials,
            prep_r: PreparedInput::new(d),
            prep_k: PreparedInput::new(d),
            prep_v: PreparedInput::new(d),
            x_shift_wa: vec![0.0; d].into_boxed_slice(),
            x_shift_g: vec![0.0; d].into_boxed_slice(),
            q_wa: vec![0_i8; max_in].into_boxed_slice(),
            q_g: vec![0_i8; max_in].into_boxed_slice(),
            q_v: vec![0_i8; max_in].into_boxed_slice(),
            lora_g: vec![0.0; cfg.gate_lora_dim.max(1)].into_boxed_slice(),
            lora_v: vec![0.0; cfg.v_lora_dim.max(1)].into_boxed_slice(),
        }
    }
}

/// Buffers pré-alocados sob demanda para processar 4 tokens simultâneos (`matmul4_into`)
/// com zero alocações no heap por bloco de 4 tokens.
#[derive(Debug, Clone)]
struct Rwkv7Chunk4Scratch {
    x_emb: [Box<[f32]>; 4],
    x: [Box<[f32]>; 4],
    x_ln: [Box<[f32]>; 4],
    v_first: [Box<[f32]>; 4],
    dx: [Box<[f32]>; 4],
    x_shift: [Box<[f32]>; 4],
    r: [Box<[f32]>; 4],
    k: [Box<[f32]>; 4],
    v: [Box<[f32]>; 4],
    w_logit: [Box<[f32]>; 4],
    a_vec: [Box<[f32]>; 4],
    g_vec: [Box<[f32]>; 4],
    lora_buf: [Box<[f32]>; 4],
    rwkv: [Box<[f32]>; 4],
    tm_out: [Box<[f32]>; 4],
    cm_k: [Box<[f32]>; 4],
    q_input: [Box<[i8]>; 4],
    cm_chunk_rows: usize,
    cm_partials: Box<[[Box<[f32]>; 4]]>,
    prep_r: [PreparedInput; 4],
    prep_k: [PreparedInput; 4],
    prep_v: [PreparedInput; 4],
    x_shift_wa: [Box<[f32]>; 4],
    x_shift_g: [Box<[f32]>; 4],
    q_wa: [Box<[i8]>; 4],
    q_g: [Box<[i8]>; 4],
    q_v: [Box<[i8]>; 4],
    lora_g: [Box<[f32]>; 4],
    lora_v: [Box<[f32]>; 4],
}

impl Rwkv7Chunk4Scratch {
    fn new(cfg: &Rwkv7Config) -> Self {
        let d = cfg.d_model;
        let max_lora = cfg
            .decay_lora_dim
            .max(cfg.a_lora_dim)
            .max(cfg.v_lora_dim)
            .max(cfg.gate_lora_dim)
            .max(1);
        let max_in = d.max(cfg.ffn_dim).max(max_lora);

        let f32_x4 = |len: usize| std::array::from_fn(|_| vec![0.0_f32; len].into_boxed_slice());
        let i8_x4 = |len: usize| std::array::from_fn(|_| vec![0_i8; len].into_boxed_slice());

        let cm_chunk_rows = fused_cm_chunk_rows(cfg.ffn_dim);
        let cm_n_chunks = cfg.ffn_dim.div_ceil(cm_chunk_rows).max(1);
        let cm_partials: Box<[[Box<[f32]>; 4]]> = (0..cm_n_chunks)
            .map(|_| std::array::from_fn(|_| vec![0.0_f32; d].into_boxed_slice()))
            .collect();

        Self {
            x_emb: f32_x4(d),
            x: f32_x4(d),
            x_ln: f32_x4(d),
            v_first: f32_x4(d),
            dx: f32_x4(d),
            x_shift: f32_x4(d),
            r: f32_x4(d),
            k: f32_x4(d),
            v: f32_x4(d),
            w_logit: f32_x4(d),
            a_vec: f32_x4(d),
            g_vec: f32_x4(d),
            lora_buf: f32_x4(max_lora),
            rwkv: f32_x4(d),
            tm_out: f32_x4(d),
            cm_k: f32_x4(cfg.ffn_dim),
            q_input: i8_x4(max_in),
            cm_chunk_rows,
            cm_partials,
            prep_r: std::array::from_fn(|_| PreparedInput::new(d)),
            prep_k: std::array::from_fn(|_| PreparedInput::new(d)),
            prep_v: std::array::from_fn(|_| PreparedInput::new(d)),
            x_shift_wa: f32_x4(d),
            x_shift_g: f32_x4(d),
            q_wa: i8_x4(max_in),
            q_g: i8_x4(max_in),
            q_v: i8_x4(max_in),
            lora_g: f32_x4(cfg.gate_lora_dim.max(1)),
            lora_v: f32_x4(cfg.v_lora_dim.max(1)),
        }
    }
}

/// Métricas observáveis do reuso de estado recorrente O(1) entre turnos do [`Rwkv7Llm`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefixCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub tokens_reused: u64,
    pub tokens_prefilled: u64,
}

#[derive(Debug, Default)]
struct PrefixStateCache {
    tokens: Vec<TokenId>,
    layers_snapshot: Option<Box<[Rwkv7LayerState]>>,
    h_prefill: Vec<f32>,
    token_byte_ends: Vec<usize>,
    working_state: Option<Rwkv7State>,
    stats: PrefixCacheStats,
}

fn copy_layers(dst: &mut [Rwkv7LayerState], src: &[Rwkv7LayerState]) {
    for (d_layer, s_layer) in dst.iter_mut().zip(src.iter()) {
        d_layer.prev_x_tm.copy_from_slice(&s_layer.prev_x_tm);
        d_layer.prev_x_cm.copy_from_slice(&s_layer.prev_x_cm);
        d_layer.state_mat.copy_from_slice(&s_layer.state_mat);
    }
}

fn common_prefix_len(a: &[TokenId], b: &[TokenId]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Estado recorrente estritamente O(1) do RWKV-v7 (zero KV-Cache, zero alocações no decode).
#[derive(Debug, Clone)]
pub struct Rwkv7State {
    layers: Box<[Rwkv7LayerState]>,
    scratch: Rwkv7Scratch,
    pub total_ffn_cols: u64,
    pub active_ffn_cols: u64,
    pub total_ffn_bytes: u64,
    pub read_ffn_bytes: u64,
    probe_control: Option<std::sync::Arc<std::sync::atomic::AtomicU32>>,
    probe: Option<WkvProbeTracker>,
}

impl Rwkv7State {
    /// Calcula a norma RMS (energia) de cada cabeca WKV-7 (`n_layers * n_heads`).
    #[must_use]
    pub fn head_rms_energies(&self, n_layers: usize, n_heads: usize, head_dim: usize) -> Vec<f32> {
        let head_len = head_dim.saturating_mul(head_dim);
        let total_heads = n_layers.saturating_mul(n_heads);
        let mut out = Vec::with_capacity(total_heads);
        if head_len == 0 {
            out.resize(total_heads, 0.0);
            return out;
        }
        for layer_idx in 0..n_layers {
            let Some(layer) = self.layers.get(layer_idx) else {
                out.resize(out.len().saturating_add(n_heads), 0.0);
                continue;
            };
            let slice: &[f32] = &layer.state_mat;
            for h in 0..n_heads {
                let start = h.saturating_mul(head_len);
                let end = start.saturating_add(head_len).min(slice.len());
                if start >= end {
                    out.push(0.0);
                    continue;
                }
                let mut sum_sq = 0.0_f32;
                for &v in &slice[start..end] {
                    sum_sq += v * v;
                }
                out.push((sum_sq / (end - start) as f32).sqrt());
            }
        }
        out
    }

    #[must_use]
    pub fn new(cfg: &Rwkv7Config) -> Self {
        let n_heads = cfg.d_model / cfg.head_dim.max(1);
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            layers.push(Rwkv7LayerState::new(cfg.d_model, n_heads, cfg.head_dim));
        }

        Self {
            layers: layers.into_boxed_slice(),
            scratch: Rwkv7Scratch::new(cfg),
            total_ffn_cols: 0,
            active_ffn_cols: 0,
            total_ffn_bytes: 0,
            read_ffn_bytes: 0,
            probe_control: None,
            probe: None,
        }
    }

    pub fn set_probe_control(
        &mut self,
        control: Option<std::sync::Arc<std::sync::atomic::AtomicU32>>,
    ) {
        self.probe_control = control;
        if self.probe_control.is_none() {
            self.probe = None;
        }
    }

    #[must_use]
    pub fn probe_control(&self) -> Option<std::sync::Arc<std::sync::atomic::AtomicU32>> {
        self.probe_control.clone()
    }

    #[must_use]
    pub fn probe_single_snapshot(&self) -> Option<WkvProbeSnapshot> {
        self.probe.as_ref().and_then(WkvProbeTracker::last_single)
    }

    #[must_use]
    pub fn probe_chunk4_snapshot(&self, slot: usize) -> Option<WkvProbeSnapshot> {
        self.probe.as_ref().and_then(|p| p.last_chunk4(slot))
    }

    fn sync_probe_from_control(&mut self, n_layers: usize, n_heads: usize, head_dim: usize) {
        let Some(atom) = self.probe_control.as_ref() else {
            return;
        };
        let ctrl = ProbeControl::unpack(atom.load(std::sync::atomic::Ordering::Relaxed));
        if !ctrl.is_enabled() || n_layers == 0 || n_heads == 0 || head_dim == 0 {
            self.probe = None;
            return;
        }
        let layer_ix = ctrl.layer_ix().min(n_layers.saturating_sub(1));
        let head_ix = ctrl.head_ix().min(n_heads.saturating_sub(1));
        let already_synced = self.probe.as_ref().is_some_and(|p| {
            p.matches_config(layer_ix, head_ix, ctrl.format(), ctrl.reset_gen())
        });
        if already_synced {
            return;
        }
        let mut tracker = WkvProbeTracker::new(
            layer_ix,
            head_ix,
            head_dim,
            ctrl.format(),
            ctrl.reset_gen(),
        );
        let mat_len = head_dim.saturating_mul(head_dim);
        let start = head_ix.saturating_mul(mat_len);
        let end = start.saturating_add(mat_len);
        if let Some(layer) = self.layers.get(layer_ix)
            && let Some(s_slice) = layer.state_mat.get(start..end)
        {
            tracker.seed_state(s_slice);
        }
        self.probe = Some(tracker);
    }

    /// Bytes fixos ocupados pelos estados recorrentes das camadas em RAM.
    #[must_use]
    pub fn state_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| {
                (l.prev_x_tm.len() + l.prev_x_cm.len())
                    .saturating_mul(std::mem::size_of::<f32>())
                    .saturating_add(l.state_mat.len().saturating_mul(std::mem::size_of::<f32>()))
            })
            .sum()
    }

    /// Fração de colunas da FFN fisicamente puladas por estarem zeradas pelo `ReLU²` (0.0 .. 1.0).
    #[must_use]
    pub fn ffn_sparsity_ratio(&self) -> f64 {
        if self.total_ffn_cols == 0 {
            return 0.0;
        }
        1.0 - (self.active_ffn_cols as f64) / (self.total_ffn_cols as f64)
    }

    /// Fração física de bytes da FFN que não precisaram ser lidos da RAM (0.0 .. 1.0).
    #[must_use]
    pub fn ffn_ram_skip_ratio(&self) -> f64 {
        if self.total_ffn_bytes == 0 {
            return 0.0;
        }
        1.0 - (self.read_ffn_bytes as f64) / (self.total_ffn_bytes as f64)
    }

    /// Zera apenas os estados recorrentes e contadores, preservando as alocações de `layers` e `scratch`.
    pub fn reset_recurrent_zero(&mut self) {
        for layer in self.layers.iter_mut() {
            layer.prev_x_tm.fill(0.0);
            layer.prev_x_cm.fill(0.0);
            layer.state_mat.fill(0.0);
        }
        self.total_ffn_cols = 0;
        self.active_ffn_cols = 0;
        self.total_ffn_bytes = 0;
        self.read_ffn_bytes = 0;
    }
}

/// Motor nativo RWKV-v7 ("Goose") em Rust puro com W8A8, pulo de zeros `ReLU²`,
/// e constrained decoding via `llguidance` + `TokTrie` (RWKV World 65k).
pub struct Rwkv7Llm {
    cfg: Rwkv7Config,
    tok_trie: TokTrie,
    emb: EmbeddingTable,
    ln_in: LayerNormWeights,
    blocks: Box<[Rwkv7BlockWeights]>,
    ln_out: LayerNormWeights,
    head: QuantizedMatrix,
    isa_head: Option<IsaHeadWeights>,
    max_new_tokens: usize,
    prefix_cache: Mutex<PrefixStateCache>,
}

impl std::fmt::Debug for Rwkv7Llm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Rwkv7Llm")
            .field("cfg", &self.cfg)
            .field("isa_head_enabled", &self.isa_head.is_some())
            .field("total_weight_bytes", &self.total_weight_bytes())
            .finish_non_exhaustive()
    }
}

impl Rwkv7Llm {
    /// Carrega o modelo resolvido pelo [`ns_core::models::ModelRegistry`],
    /// respeitando `resolved.dir` e a política `resolved.quant` (com fallback para `NS_WEIGHT_QUANT`).
    ///
    /// # Errors
    ///
    /// Retorna [`LlmError`] se algum arquivo estiver ausente, inválido ou se os tensores falharem.
    pub fn load_resolved(resolved: &ResolvedModel) -> Result<Self, LlmError> {
        Self::load_dir_with_quant(&resolved.dir, resolved.quant)
    }

    /// Carrega `config.json`, `vocab.bin` e `model.safetensors` usando `NS_WEIGHT_QUANT` (padrão `q4_large`).
    ///
    /// # Errors
    ///
    /// Retorna [`LlmError`] se algum arquivo estiver ausente, inválido ou se os tensores falharem.
    pub fn load_dir(dir: impl AsRef<Path>) -> Result<Self, LlmError> {
        Self::load_dir_with_quant(dir, None)
    }

    /// Carrega `config.json`, `vocab.bin` e `model.safetensors` aplicando opcionalmente `quant`.
    /// Quando `quant` é `None`, usa [`QuantFormat::policy_from_env`].
    ///
    /// # Errors
    ///
    /// Retorna [`LlmError`] se algum arquivo estiver ausente, inválido ou se os tensores falharem.
    /// Carrega sempre a partir de `config.json` + `model.safetensors`, ignorando eventual `model.nsq4`.
    ///
    /// # Errors
    /// Retorna [`LlmError::ModelLoad`] em caso de erro de I/O, JSON ou pesos inválidos.
    pub fn load_safetensors_dir(
        dir: impl AsRef<Path>,
        quant: Option<QuantChoice>,
    ) -> Result<Self, LlmError> {
        let dir_ref = dir.as_ref();
        let cfg_text = std::fs::read_to_string(dir_ref.join("config.json"))
            .map_err(|err| LlmError::ModelLoad(format!("failed to read config.json: {err}")))?;
        let cfg: Rwkv7Config = serde_json::from_str(&cfg_text)?;

        let vocab_bytes = std::fs::read(dir_ref.join(&cfg.vocab_file)).map_err(|err| {
            LlmError::ModelLoad(format!("failed to read '{}': {err}", cfg.vocab_file))
        })?;
        let weights_bytes = std::fs::read(dir_ref.join("model.safetensors")).map_err(|err| {
            LlmError::ModelLoad(format!("failed to read model.safetensors: {err}"))
        })?;

        let policy = quant.unwrap_or_else(QuantFormat::policy_from_env);
        Self::from_parts_with_policy(cfg, &vocab_bytes, &weights_bytes, policy)
    }

    pub fn load_dir_with_quant(
        dir: impl AsRef<Path>,
        quant: Option<QuantChoice>,
    ) -> Result<Self, LlmError> {
        let dir_ref = dir.as_ref();
        if dir_ref.is_file() {
            return Self::load_nsq4(dir_ref);
        }
        let disable_nsq4 = matches!(
            std::env::var("NS_DISABLE_NSQ4")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("1" | "true" | "TRUE" | "yes")
        );
        let nsq4_path = dir_ref.join("model.nsq4");
        if !disable_nsq4 && quant.is_none() && nsq4_path.is_file() {
            return Self::load_nsq4(nsq4_path);
        }
        Self::load_safetensors_dir(dir_ref, quant)
    }

    /// Serializa o modelo já quantizado (incluindo `vocab.bin` e `Rwkv7Config`)
    /// em um único arquivo `.nsq4` alinhado a 64 bytes para carga instantânea via `mmap`.
    ///
    /// # Errors
    /// Retorna [`LlmError::ModelLoad`] em caso de erro de serialização/I/O ou arquitetura não suportada.
    pub fn save_nsq4(&self, path: impl AsRef<Path>, vocab_bin: &[u8]) -> Result<(), LlmError> {
        let mut w = Nsq4Writer::new(self.cfg.clone(), vocab_bin);

        match &self.emb {
            EmbeddingTable::F32 { data, .. } => w.push_f32("emb.weight", data),
            EmbeddingTable::I8 {
                data,
                scales,
                d_model,
            } => w.push_w8("emb.weight", data.len() / *d_model, *d_model, data, scales),
        }

        w.push_f32("ln_in.weight", &self.ln_in.weight);
        w.push_f32("ln_in.bias", &self.ln_in.bias);

        for (layer, block) in self.blocks.iter().enumerate() {
            let bp = format!("blocks.{layer}");
            let tm = format!("{bp}.tm");
            let cm = format!("{bp}.cm");

            w.push_f32(format!("{bp}.ln1.weight"), &block.ln1.weight);
            w.push_f32(format!("{bp}.ln1.bias"), &block.ln1.bias);

            w.push_f32(format!("{tm}.x_r"), &block.tm.x_r);
            w.push_f32(format!("{tm}.x_w"), &block.tm.x_w);
            w.push_f32(format!("{tm}.x_k"), &block.tm.x_k);
            w.push_f32(format!("{tm}.x_v"), &block.tm.x_v);
            w.push_f32(format!("{tm}.x_a"), &block.tm.x_a);
            w.push_f32(format!("{tm}.x_g"), &block.tm.x_g);

            block
                .tm
                .receptance
                .write_to_nsq4(&format!("{tm}.receptance.weight"), &mut w);
            block
                .tm
                .key
                .write_to_nsq4(&format!("{tm}.key.weight"), &mut w);
            block
                .tm
                .value
                .write_to_nsq4(&format!("{tm}.value.weight"), &mut w);
            block
                .tm
                .output
                .write_to_nsq4(&format!("{tm}.output.weight"), &mut w);

            w.push_f32(format!("{tm}.w0"), &block.tm.w0);
            block
                .tm
                .w1
                .write_to_nsq4(&format!("{tm}.w1.weight"), &mut w);
            block
                .tm
                .w2
                .write_to_nsq4(&format!("{tm}.w2.weight"), &mut w);

            w.push_f32(format!("{tm}.a0"), &block.tm.a0);
            block
                .tm
                .a1
                .write_to_nsq4(&format!("{tm}.a1.weight"), &mut w);
            block
                .tm
                .a2
                .write_to_nsq4(&format!("{tm}.a2.weight"), &mut w);

            if let Some(vr) = &block.tm.v_res {
                w.push_f32(format!("{tm}.v0"), &vr.v0);
                vr.v1.write_to_nsq4(&format!("{tm}.v1.weight"), &mut w);
                vr.v2.write_to_nsq4(&format!("{tm}.v2.weight"), &mut w);
            }

            block
                .tm
                .g1
                .write_to_nsq4(&format!("{tm}.g1.weight"), &mut w);
            block
                .tm
                .g2
                .write_to_nsq4(&format!("{tm}.g2.weight"), &mut w);

            w.push_f32(format!("{tm}.k_k"), &block.tm.k_k);
            w.push_f32(format!("{tm}.k_a"), &block.tm.k_a);
            w.push_f32(format!("{tm}.r_k"), &block.tm.r_k);
            w.push_f32(format!("{tm}.ln_x.weight"), &block.tm.ln_x.weight);
            w.push_f32(format!("{tm}.ln_x.bias"), &block.tm.ln_x.bias);

            w.push_f32(format!("{bp}.ln2.weight"), &block.ln2.weight);
            w.push_f32(format!("{bp}.ln2.bias"), &block.ln2.bias);
            w.push_f32(format!("{cm}.x_k"), &block.cm.x_k);

            match &block.cm.ffn {
                ChannelMixingFfn::Dense {
                    key,
                    value,
                } => {
                    key.write_to_nsq4(&format!("{cm}.key.weight"), &mut w);
                    value.write_to_nsq4(&format!("{cm}.value.weight"), &mut w);
                }
                ChannelMixingFfn::SparseMoe(_) => {
                    return Err(LlmError::ModelLoad(
                        "nsq4 save for SparseMoe is not implemented yet".to_owned(),
                    ));
                }
            }
        }

        w.push_f32("ln_out.weight", &self.ln_out.weight);
        w.push_f32("ln_out.bias", &self.ln_out.bias);
        self.head.write_to_nsq4("head.weight", &mut w);

        if let Some(isa) = &self.isa_head {
            w.push_f32("isa.op_emb.weight", &isa.op_emb);
            w.push_f32("isa.op_head.weight", &isa.op_head);
            w.push_f32("isa.num_emb.weight", &isa.num_emb);
            w.push_f32("isa.num_head.weight", &isa.num_head);
            w.push_f32("isa.ctl_emb.weight", &isa.ctl_emb);
            w.push_f32("isa.ctl_head.weight", &isa.ctl_head);
            w.push_f32("isa.ptr_q.weight", &isa.ptr_q);
            w.push_f32("isa.ptr_k.weight", &isa.ptr_k);
            w.push_f32("isa.ptr_in.weight", &isa.ptr_in);
            w.push_f32("isa.ptr_tag", &isa.ptr_tag);
        }

        w.write_to_file(path)
    }

    /// Abre um modelo `.nsq4` via `mmap` zero-copy (carga instantânea, sem cópia de pesos na RAM).
    ///
    /// # Errors
    /// Retorna [`LlmError::ModelLoad`] se o arquivo estiver ausente, corrompido ou incompatível.
    pub fn load_nsq4(path: impl AsRef<Path>) -> Result<Self, LlmError> {
        let archive = Nsq4Archive::open(path)?;
        let cfg = archive.config().clone();
        if cfg.moe_num_experts > 0 {
            return Err(LlmError::ModelLoad(
                "nsq4 load for SparseMoe is not implemented yet".to_owned(),
            ));
        }

        let d = cfg.d_model;
        let ffn = cfg.ffn_dim;
        let vocab_bin = archive.vocab_bytes()?;
        let words = parse_vocab_bin(vocab_bin, cfg.vocab_size)?;
        let vocab_u32 = u32::try_from(cfg.vocab_size)
            .map_err(|_| LlmError::InvalidConfig("vocab_size exceeds u32"))?;
        let eos_u32 = TokenId::try_from(cfg.eos_token_id)
            .map_err(|_| LlmError::InvalidConfig("eos_token_id exceeds u32"))?;

        let rx_info = TokRxInfo::new(vocab_u32, eos_u32);
        let tok_trie = TokTrie::from(&rx_info, &words);

        let emb_e = archive.entry("emb.weight")?;
        let emb = match emb_e.kind {
            Nsq4TensorKind::F32 => {
                if emb_e.out_dim != cfg.vocab_size.saturating_mul(d) {
                    return Err(LlmError::ModelLoad(format!(
                        "nsq4 emb.weight len {} != {}",
                        emb_e.out_dim,
                        cfg.vocab_size.saturating_mul(d)
                    )));
                }
                EmbeddingTable::F32 {
                    data: archive.map_buf(emb_e.data_offset, emb_e.data_bytes)?,
                    d_model: d,
                }
            }
            Nsq4TensorKind::W8 => {
                if emb_e.out_dim != cfg.vocab_size || emb_e.in_dim != d {
                    return Err(LlmError::ModelLoad(format!(
                        "nsq4 emb.weight shape [{}, {}] != [{}, {}]",
                        emb_e.out_dim, emb_e.in_dim, cfg.vocab_size, d
                    )));
                }
                EmbeddingTable::I8 {
                    data: archive.map_buf(emb_e.data_offset, emb_e.data_bytes)?,
                    scales: archive.map_buf(emb_e.scales_offset, emb_e.scales_bytes)?,
                    d_model: d,
                }
            }
            other => {
                return Err(LlmError::ModelLoad(format!(
                    "nsq4 emb.weight unexpected kind {other:?}"
                )));
            }
        };

        let ln_in = LayerNormWeights {
            weight: archive.load_f32_boxed("ln_in.weight", d)?,
            bias: archive.load_f32_boxed("ln_in.bias", d)?,
        };

        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for layer in 0..cfg.n_layers {
            let bp = format!("blocks.{layer}");
            let tm = format!("{bp}.tm");
            let cm = format!("{bp}.cm");

            let ln1 = LayerNormWeights {
                weight: archive.load_f32_boxed(&format!("{bp}.ln1.weight"), d)?,
                bias: archive.load_f32_boxed(&format!("{bp}.ln1.bias"), d)?,
            };

            let w_lora = archive.entry(&format!("{tm}.w1.weight"))?.out_dim;
            let a_lora = archive.entry(&format!("{tm}.a1.weight"))?.out_dim;
            let g_lora = archive.entry(&format!("{tm}.g1.weight"))?.out_dim;

            let v_res = if archive.has_tensor(&format!("{tm}.v0")) {
                let v_lora = archive.entry(&format!("{tm}.v1.weight"))?.out_dim;
                Some(ValueResidualWeights {
                    v0: archive.load_f32_boxed(&format!("{tm}.v0"), d)?,
                    v1: QuantizedMatrix::load_from_nsq4(
                        &archive,
                        &format!("{tm}.v1.weight"),
                        v_lora,
                        d,
                    )?,
                    v2: QuantizedMatrix::load_from_nsq4(
                        &archive,
                        &format!("{tm}.v2.weight"),
                        d,
                        v_lora,
                    )?,
                    lora_dim: v_lora,
                })
            } else {
                None
            };

            let tm_weights = Rwkv7TimeMixingWeights {
                x_r: archive.load_f32_boxed(&format!("{tm}.x_r"), d)?,
                x_w: archive.load_f32_boxed(&format!("{tm}.x_w"), d)?,
                x_k: archive.load_f32_boxed(&format!("{tm}.x_k"), d)?,
                x_v: archive.load_f32_boxed(&format!("{tm}.x_v"), d)?,
                x_a: archive.load_f32_boxed(&format!("{tm}.x_a"), d)?,
                x_g: archive.load_f32_boxed(&format!("{tm}.x_g"), d)?,
                receptance: QuantizedMatrix::load_from_nsq4(
                    &archive,
                    &format!("{tm}.receptance.weight"),
                    d,
                    d,
                )?,
                key: QuantizedMatrix::load_from_nsq4(&archive, &format!("{tm}.key.weight"), d, d)?,
                value: QuantizedMatrix::load_from_nsq4(
                    &archive,
                    &format!("{tm}.value.weight"),
                    d,
                    d,
                )?,
                output: QuantizedMatrix::load_from_nsq4(
                    &archive,
                    &format!("{tm}.output.weight"),
                    d,
                    d,
                )?,
                w0: archive.load_f32_boxed(&format!("{tm}.w0"), d)?,
                w1: QuantizedMatrix::load_from_nsq4(
                    &archive,
                    &format!("{tm}.w1.weight"),
                    w_lora,
                    d,
                )?,
                w2: QuantizedMatrix::load_from_nsq4(
                    &archive,
                    &format!("{tm}.w2.weight"),
                    d,
                    w_lora,
                )?,
                a0: archive.load_f32_boxed(&format!("{tm}.a0"), d)?,
                a1: QuantizedMatrix::load_from_nsq4(
                    &archive,
                    &format!("{tm}.a1.weight"),
                    a_lora,
                    d,
                )?,
                a2: QuantizedMatrix::load_from_nsq4(
                    &archive,
                    &format!("{tm}.a2.weight"),
                    d,
                    a_lora,
                )?,
                v_res,
                g1: QuantizedMatrix::load_from_nsq4(
                    &archive,
                    &format!("{tm}.g1.weight"),
                    g_lora,
                    d,
                )?,
                g2: QuantizedMatrix::load_from_nsq4(
                    &archive,
                    &format!("{tm}.g2.weight"),
                    d,
                    g_lora,
                )?,
                k_k: archive.load_f32_boxed(&format!("{tm}.k_k"), d)?,
                k_a: archive.load_f32_boxed(&format!("{tm}.k_a"), d)?,
                r_k: archive.load_f32_boxed(&format!("{tm}.r_k"), d)?,
                ln_x: LayerNormWeights {
                    weight: archive.load_f32_boxed(&format!("{tm}.ln_x.weight"), d)?,
                    bias: archive.load_f32_boxed(&format!("{tm}.ln_x.bias"), d)?,
                },
            };

            let ln2 = LayerNormWeights {
                weight: archive.load_f32_boxed(&format!("{bp}.ln2.weight"), d)?,
                bias: archive.load_f32_boxed(&format!("{bp}.ln2.bias"), d)?,
            };


            let cm_weights = Rwkv7ChannelMixingWeights {
                x_k: archive.load_f32_boxed(&format!("{cm}.x_k"), d)?,
                ffn: ChannelMixingFfn::Dense {
                    key: QuantizedMatrix::load_from_nsq4(
                        &archive,
                        &format!("{cm}.key.weight"),
                        ffn,
                        d,
                    )?,
                    value: SparseColQuantizedMatrix::load_from_nsq4(
                        &archive,
                        &format!("{cm}.value.weight"),
                        d,
                        ffn,
                    )?,
                },
            };

            blocks.push(Rwkv7BlockWeights {
                ln1,
                tm: tm_weights,
                ln2,
                cm: cm_weights,
            });
        }

        let ln_out = LayerNormWeights {
            weight: archive.load_f32_boxed("ln_out.weight", d)?,
            bias: archive.load_f32_boxed("ln_out.bias", d)?,
        };
        let head = QuantizedMatrix::load_from_nsq4(&archive, "head.weight", cfg.vocab_size, d)?;

        let isa_head = if archive.has_tensor("isa.ptr_tag") {
            let num_vocab = archive.entry("isa.num_emb.weight")?.out_dim / d;
            let ptr_dim = archive.entry("isa.ptr_q.weight")?.out_dim / d;
            Some(IsaHeadWeights {
                d_model: d,
                ptr_dim,
                num_vocab,
                op_emb: archive.load_f32_boxed("isa.op_emb.weight", ISA_OP_COUNT * d)?,
                op_head: archive.load_f32_boxed("isa.op_head.weight", ISA_OP_COUNT * d)?,
                num_emb: archive.load_f32_boxed("isa.num_emb.weight", num_vocab * d)?,
                num_head: archive.load_f32_boxed("isa.num_head.weight", num_vocab * d)?,
                ctl_emb: archive.load_f32_boxed("isa.ctl_emb.weight", ISA_CTL_COUNT * d)?,
                ctl_head: archive.load_f32_boxed("isa.ctl_head.weight", ISA_CTL_COUNT * d)?,
                ptr_q: archive.load_f32_boxed("isa.ptr_q.weight", ptr_dim * d)?,
                ptr_k: archive.load_f32_boxed("isa.ptr_k.weight", ptr_dim * d)?,
                ptr_in: archive.load_f32_boxed("isa.ptr_in.weight", d * ptr_dim)?,
                ptr_tag: archive.load_f32_boxed("isa.ptr_tag", d)?,
            })
        } else {
            None
        };

        Ok(Self {
            cfg,
            tok_trie,
            emb,
            ln_in,
            blocks: blocks.into_boxed_slice(),
            ln_out,
            head,
            isa_head,
            max_new_tokens: 256,
            prefix_cache: Mutex::new(PrefixStateCache::default()),
        })
    }

    /// Constrói o motor completo em RAM a partir de `config`, `vocab.bin` e `model.safetensors`
    /// usando a política configurada em `NS_WEIGHT_QUANT`.
    ///
    /// # Errors
    ///
    /// Retorna [`LlmError`] se dimensões, vocabulário ou tensores forem inválidos.
    pub fn from_parts(
        cfg: Rwkv7Config,
        vocab_bin: &[u8],
        safetensors_bytes: &[u8],
    ) -> Result<Self, LlmError> {
        Self::from_parts_with_policy(
            cfg,
            vocab_bin,
            safetensors_bytes,
            QuantFormat::policy_from_env(),
        )
    }

    /// Constrói o motor completo em RAM aplicando explicitamente a política de quantização `policy`.
    ///
    /// # Errors
    ///
    /// Retorna [`LlmError`] se dimensões, vocabulário ou tensores forem inválidos.
    pub fn from_parts_with_policy(
        cfg: Rwkv7Config,
        vocab_bin: &[u8],
        safetensors_bytes: &[u8],
        policy: QuantChoice,
    ) -> Result<Self, LlmError> {
        if cfg.head_dim == 0 || !cfg.d_model.is_multiple_of(cfg.head_dim) {
            return Err(LlmError::InvalidConfig(
                "d_model must be divisible by positive head_dim",
            ));
        }

        let words = parse_vocab_bin(vocab_bin, cfg.vocab_size)?;
        let vocab_u32 = u32::try_from(cfg.vocab_size)
            .map_err(|_| LlmError::InvalidConfig("vocab_size exceeds u32"))?;
        let eos_u32 = TokenId::try_from(cfg.eos_token_id)
            .map_err(|_| LlmError::InvalidConfig("eos_token_id exceeds u32"))?;

        let rx_info = TokRxInfo::new(vocab_u32, eos_u32);
        let tok_trie = TokTrie::from(&rx_info, &words);

        let st = SafeTensors::deserialize(safetensors_bytes)
            .map_err(|err| LlmError::ModelLoad(format!("invalid safetensors buffer: {err}")))?;

        let d = cfg.d_model;
        let ffn = cfg.ffn_dim;
        let v = cfg.vocab_size;

        let emb = EmbeddingTable::load(&st, v, d)?;
        let ln_in = read_ln(&st, "ln_in", d)?;

        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let bp = format!("blocks.{i}");
            let ln1 = read_ln(&st, &format!("{bp}.ln1"), d)?;

            let v_res = if i > 0 {
                Some(ValueResidualWeights {
                    v0: read_f32_boxed(&st, &format!("{bp}.tm.v0"), &[d])?,
                    v1: QuantizedMatrix::load_from_safetensors_with_policy(
                        &st,
                        &format!("{bp}.tm.v1.weight"),
                        cfg.v_lora_dim,
                        d,
                        policy,
                    )?,
                    v2: QuantizedMatrix::load_from_safetensors_with_policy(
                        &st,
                        &format!("{bp}.tm.v2.weight"),
                        d,
                        cfg.v_lora_dim,
                        policy,
                    )?,
                    lora_dim: cfg.v_lora_dim,
                })
            } else {
                None
            };

            let tm = Rwkv7TimeMixingWeights {
                x_r: read_f32_boxed(&st, &format!("{bp}.tm.x_r"), &[d])?,
                x_w: read_f32_boxed(&st, &format!("{bp}.tm.x_w"), &[d])?,
                x_k: read_f32_boxed(&st, &format!("{bp}.tm.x_k"), &[d])?,
                x_v: read_f32_boxed(&st, &format!("{bp}.tm.x_v"), &[d])?,
                x_a: read_f32_boxed(&st, &format!("{bp}.tm.x_a"), &[d])?,
                x_g: read_f32_boxed(&st, &format!("{bp}.tm.x_g"), &[d])?,
                receptance: QuantizedMatrix::load_from_safetensors_with_policy(
                    &st,
                    &format!("{bp}.tm.receptance.weight"),
                    d,
                    d,
                    policy,
                )?,
                key: QuantizedMatrix::load_from_safetensors_with_policy(
                    &st,
                    &format!("{bp}.tm.key.weight"),
                    d,
                    d,
                    policy,
                )?,
                value: QuantizedMatrix::load_from_safetensors_with_policy(
                    &st,
                    &format!("{bp}.tm.value.weight"),
                    d,
                    d,
                    policy,
                )?,
                output: QuantizedMatrix::load_from_safetensors_with_policy(
                    &st,
                    &format!("{bp}.tm.output.weight"),
                    d,
                    d,
                    policy,
                )?,
                w0: read_f32_boxed(&st, &format!("{bp}.tm.w0"), &[d])?,
                w1: QuantizedMatrix::load_from_safetensors_with_policy(
                    &st,
                    &format!("{bp}.tm.w1.weight"),
                    cfg.decay_lora_dim,
                    d,
                    policy,
                )?,
                w2: QuantizedMatrix::load_from_safetensors_with_policy(
                    &st,
                    &format!("{bp}.tm.w2.weight"),
                    d,
                    cfg.decay_lora_dim,
                    policy,
                )?,
                a0: read_f32_boxed(&st, &format!("{bp}.tm.a0"), &[d])?,
                a1: QuantizedMatrix::load_from_safetensors_with_policy(
                    &st,
                    &format!("{bp}.tm.a1.weight"),
                    cfg.a_lora_dim,
                    d,
                    policy,
                )?,
                a2: QuantizedMatrix::load_from_safetensors_with_policy(
                    &st,
                    &format!("{bp}.tm.a2.weight"),
                    d,
                    cfg.a_lora_dim,
                    policy,
                )?,
                v_res,
                g1: QuantizedMatrix::load_from_safetensors_with_policy(
                    &st,
                    &format!("{bp}.tm.g1.weight"),
                    cfg.gate_lora_dim,
                    d,
                    policy,
                )?,
                g2: QuantizedMatrix::load_from_safetensors_with_policy(
                    &st,
                    &format!("{bp}.tm.g2.weight"),
                    d,
                    cfg.gate_lora_dim,
                    policy,
                )?,
                k_k: read_f32_boxed(&st, &format!("{bp}.tm.k_k"), &[d])?,
                k_a: read_f32_boxed(&st, &format!("{bp}.tm.k_a"), &[d])?,
                r_k: read_f32_boxed(&st, &format!("{bp}.tm.r_k"), &[d])?,
                ln_x: read_ln(&st, &format!("{bp}.tm.ln_x"), d)?,
            };

            let ln2 = read_ln(&st, &format!("{bp}.ln2"), d)?;
            let ffn_backend = if cfg.moe_num_experts > 0 {
                ChannelMixingFfn::SparseMoe(SparseMoeFfn::load_from_safetensors_with_policy(
                    &st,
                    &format!("{bp}.cm"),
                    d,
                    ffn,
                    cfg.moe_num_experts,
                    cfg.moe_top_k,
                    cfg.moe_neuron_top_k,
                    policy,
                )?)
            } else {
                ChannelMixingFfn::Dense {
                    key: QuantizedMatrix::load_from_safetensors_with_policy(
                        &st,
                        &format!("{bp}.cm.key.weight"),
                        ffn,
                        d,
                        policy,
                    )?,
                    value: SparseColQuantizedMatrix::load_from_safetensors(
                        &st,
                        &format!("{bp}.cm.value.weight"),
                        d,
                        ffn,
                    )?,
                }
            };
            let cm = Rwkv7ChannelMixingWeights {
                x_k: read_f32_boxed(&st, &format!("{bp}.cm.x_k"), &[d])?,
                ffn: ffn_backend,
            };

            blocks.push(Rwkv7BlockWeights { ln1, tm, ln2, cm });
        }

        let ln_out = read_ln(&st, "ln_out", d)?;
        let head =
            QuantizedMatrix::load_from_safetensors_with_policy(&st, "head.weight", v, d, policy)?;
        let isa_head = if cfg.isa_ptr_dim > 0 {
            Some(IsaHeadWeights::load(
                &st,
                d,
                cfg.isa_ptr_dim,
                cfg.isa_num_vocab.max(1),
            )?)
        } else {
            None
        };

        let model = Self {
            cfg,
            tok_trie,
            emb,
            ln_in,
            blocks: blocks.into_boxed_slice(),
            ln_out,
            head,
            isa_head,
            max_new_tokens: 256,
            prefix_cache: Mutex::new(PrefixStateCache::default()),
        };

        tracing::info!(
            vocab = model.cfg.vocab_size,
            d_model = model.cfg.d_model,
            n_layers = model.cfg.n_layers,
            isa_head = model.isa_head.is_some(),
            quant_policy = %policy,
            q4_backend = crate::quant::active_q4_backend(),
            total_mib = (model.total_weight_bytes() as f64) / (1024.0 * 1024.0),
            "native rwkv-7 goose model loaded"
        );

        Ok(model)
    }

    #[must_use]
    pub fn with_max_new_tokens(mut self, max_new_tokens: usize) -> Self {
        self.max_new_tokens = max_new_tokens.max(1);
        self
    }

    #[must_use]
    pub fn config(&self) -> &Rwkv7Config {
        &self.cfg
    }

    #[must_use]
    pub fn total_weight_bytes(&self) -> usize {
        let blocks_bytes: usize = self
            .blocks
            .iter()
            .map(Rwkv7BlockWeights::weight_bytes)
            .sum();
        let isa_bytes = self
            .isa_head
            .as_ref()
            .map_or(0, IsaHeadWeights::weight_bytes);

        self.emb
            .bytes()
            .saturating_add(blocks_bytes)
            .saturating_add(self.head.weight_bytes())
            .saturating_add(isa_bytes)
    }

    /// Avança 1 token do vocabulário atualizando o estado matricial O(1) e `state.scratch.x_out`
    /// com zero alocações no heap e pulo de colunas zeradas na FFN (`ReLU²`).
    ///
    /// # Errors
    ///
    /// Retorna [`LlmError::Inference`] se `token_id` estiver fora do vocabulário.
    pub fn forward_hidden(&self, token_id: usize, state: &mut Rwkv7State) -> Result<(), LlmError> {
        self.emb.lookup_into(token_id, &mut state.scratch.x_emb)?;
        self.forward_from_x_emb(state)
    }

    /// Avança 1 passo a partir de um vetor de embedding contínuo arbitrário (`len == d_model`).
    /// Usado na decodificação ISA para injetar `op_emb`, `num_emb`, `ctl_emb` e a realimentação
    /// semântica do ponteiro de entidade (`ptr_tag + W_ptr_in * K_s`) direto no estado O(1).
    ///
    /// # Errors
    ///
    /// Retorna [`LlmError::InvalidConfig`] se `input_emb.len() != config().d_model`.
    pub fn forward_hidden_vec(
        &self,
        input_emb: &[f32],
        state: &mut Rwkv7State,
    ) -> Result<(), LlmError> {
        if input_emb.len() != self.cfg.d_model {
            return Err(LlmError::InvalidConfig(
                "input_emb length must match d_model",
            ));
        }
        state.scratch.x_emb.copy_from_slice(input_emb);
        self.forward_from_x_emb(state)
    }

    /// Núcleo compartilhado das `n_layers` camadas RWKV-7: lê `state.scratch.x_emb` e grava `state.scratch.x_out`.
    fn forward_from_x_emb(&self, state: &mut Rwkv7State) -> Result<(), LlmError> {
        let t_total = prof_start!();
        #[allow(unused_mut, clippy::let_unit_value)]
        let mut t = t_total;

        let d = self.cfg.d_model;
        let eps = self.cfg.layer_norm_eps;
        let gn_eps = self.cfg.group_norm_eps;
        let hd = self.cfg.head_dim;
        if state.probe_control.is_some() {
            state.sync_probe_from_control(self.cfg.n_layers, d / hd.max(1), hd);
        }

        let scratch = &mut state.scratch;
        layer_norm_into(&scratch.x_emb, &self.ln_in, eps, &mut scratch.x);
        prof_lap!(norms_shift_ns, t);

        for (layer_idx, (block, layer_state)) in
            self.blocks.iter().zip(state.layers.iter_mut()).enumerate()
        {
            // 1. Time-Mixing RWKV-7 (Regra Delta Generalizada)
            layer_norm_into(&scratch.x, &block.ln1, eps, &mut scratch.x_ln);
            for c in 0..d {
                scratch.dx[c] = layer_state.prev_x_tm[c] - scratch.x_ln[c];
            }
            layer_state.prev_x_tm.copy_from_slice(&scratch.x_ln);

            let tm = &block.tm;

            // Pré-quantiza `r`, `k`, `v` em < 2 µs; ao final, `scratch.x_shift` retém `shift(x_v)` para `v_res`.
            shift_into(&scratch.x_ln, &scratch.dx, &tm.x_r, &mut scratch.x_shift);
            tm.receptance
                .prepare_input(&scratch.x_shift, &mut scratch.prep_r);

            shift_into(&scratch.x_ln, &scratch.dx, &tm.x_k, &mut scratch.x_shift);
            tm.key.prepare_input(&scratch.x_shift, &mut scratch.prep_k);

            shift_into(&scratch.x_ln, &scratch.dx, &tm.x_v, &mut scratch.x_shift);
            tm.value
                .prepare_input(&scratch.x_shift, &mut scratch.prep_v);
            prof_lap!(norms_shift_ns, t);

            let w_ldim = self.cfg.decay_lora_dim;
            let a_ldim = self.cfg.a_lora_dim;
            let g_ldim = self.cfg.gate_lora_dim;

            // Única barreira Rayon para r, k, v + todos os LoRAs (w, a, g, v_res).
            {
                let x_ln: &[f32] = &scratch.x_ln;
                let dx: &[f32] = &scratch.dx;
                let x_shift_v: &[f32] = &scratch.x_shift;
                let prep_r = &scratch.prep_r;
                let prep_k = &scratch.prep_k;
                let prep_v = &scratch.prep_v;
                let r_out: &mut [f32] = &mut scratch.r;
                let k_out: &mut [f32] = &mut scratch.k;
                let v_out: &mut [f32] = &mut scratch.v;
                let w_out: &mut [f32] = &mut scratch.w_logit;
                let a_out: &mut [f32] = &mut scratch.a_vec;
                let g_out: &mut [f32] = &mut scratch.g_vec;
                let vres_out: &mut [f32] = &mut scratch.tm_out;
                let x_shift_wa: &mut [f32] = &mut scratch.x_shift_wa;
                let x_shift_g: &mut [f32] = &mut scratch.x_shift_g;
                let q_wa: &mut [i8] = &mut scratch.q_wa;
                let q_g: &mut [i8] = &mut scratch.q_g;
                let q_v: &mut [i8] = &mut scratch.q_v;
                let lora_wa: &mut [f32] = &mut scratch.lora_buf;
                let lora_g: &mut [f32] = &mut scratch.lora_g;
                let lora_v: &mut [f32] = &mut scratch.lora_v;

                rayon::scope(|s| {
                    tm.receptance
                        .spawn_matvec_in_scope(s, prep_r, r_out, TM_SCOPE_CHUNK_ROWS);
                    tm.key
                        .spawn_matvec_in_scope(s, prep_k, k_out, TM_SCOPE_CHUNK_ROWS);
                    tm.value
                        .spawn_matvec_in_scope(s, prep_v, v_out, TM_SCOPE_CHUNK_ROWS);

                    // LoRAs `w` + `a` rodando em paralelo com r/k/v
                    s.spawn(move |_| {
                        shift_into(x_ln, dx, &tm.x_w, x_shift_wa);
                        tm.w1
                            .matvec_serial_into(x_shift_wa, q_wa, &mut lora_wa[..w_ldim]);
                        for val in &mut lora_wa[..w_ldim] {
                            *val = val.tanh();
                        }
                        tm.w2.matvec_serial_into(&lora_wa[..w_ldim], q_wa, w_out);
                        for (dst, &bias) in w_out.iter_mut().zip(tm.w0.iter()) {
                            *dst += bias;
                        }

                        shift_into(x_ln, dx, &tm.x_a, x_shift_wa);
                        tm.a1
                            .matvec_serial_into(x_shift_wa, q_wa, &mut lora_wa[..a_ldim]);
                        tm.a2.matvec_serial_into(&lora_wa[..a_ldim], q_wa, a_out);
                        for (dst, &bias) in a_out.iter_mut().zip(tm.a0.iter()) {
                            *dst = sigmoid(bias + *dst);
                        }
                    });

                    // LoRA `g` rodando em paralelo com r/k/v
                    s.spawn(move |_| {
                        shift_into(x_ln, dx, &tm.x_g, x_shift_g);
                        tm.g1
                            .matvec_serial_into(x_shift_g, q_g, &mut lora_g[..g_ldim]);
                        for val in &mut lora_g[..g_ldim] {
                            *val = sigmoid(*val);
                        }
                        tm.g2.matvec_serial_into(&lora_g[..g_ldim], q_g, g_out);
                    });

                    // LoRA `v_res` (camadas > 0) rodando em paralelo com r/k/v
                    if layer_idx > 0
                        && let Some(ref vr) = tm.v_res
                    {
                        let ldim = vr.lora_dim;
                        s.spawn(move |_| {
                            vr.v1
                                .matvec_serial_into(x_shift_v, q_v, &mut lora_v[..ldim]);
                            vr.v2.matvec_serial_into(&lora_v[..ldim], q_v, vres_out);
                        });
                    }
                });
            }

            if layer_idx == 0 {
                scratch.v_first.copy_from_slice(&scratch.v);
            } else if let Some(ref vr) = tm.v_res {
                for c in 0..d {
                    let gate = sigmoid(vr.v0[c] + scratch.tm_out[c]);
                    scratch.v[c] += (scratch.v_first[c] - scratch.v[c]) * gate;
                }
            }
            prof_lap!(att_proj_ns, t);

            // Estado matricial WKV-7 diretamente em f32 (cada head 64×64 = 16 KiB na L1d).
            let head_mat_len = hd * hd;
            let probe_head = state
                .probe
                .as_ref()
                .and_then(|p| (p.layer_ix() == layer_idx).then_some(p.head_ix()));
            for (head, s_mat) in layer_state
                .state_mat
                .chunks_exact_mut(head_mat_len)
                .enumerate()
            {
                let off = head * hd;

                prepare_head_vectors(
                    &scratch.k[off..off + hd],
                    &tm.k_k[off..off + hd],
                    &tm.k_a[off..off + hd],
                    &scratch.a_vec[off..off + hd],
                    &scratch.w_logit[off..off + hd],
                    &mut scratch.kk_head,
                    &mut scratch.k_hat_head,
                    &mut scratch.w_decay_head,
                );

                wkv7_head_step(
                    s_mat,
                    &scratch.r[off..off + hd],
                    &scratch.w_decay_head,
                    &scratch.k_hat_head,
                    &scratch.v[off..off + hd],
                    &scratch.kk_head,
                    &scratch.a_vec[off..off + hd],
                    &mut scratch.ak_head,
                    &mut scratch.y_head,
                );

                if probe_head == Some(head)
                    && let Some(tracker) = state.probe.as_mut()
                {
                    let tap = WkvProbeTap {
                        layer_ix: layer_idx,
                        head_ix: head,
                        r: &scratch.r[off..off + hd],
                        w_decay: &scratch.w_decay_head,
                        k_hat: &scratch.k_hat_head,
                        v: &scratch.v[off..off + hd],
                        kk: &scratch.kk_head,
                        a: &scratch.a_vec[off..off + hd],
                        y_ref: &scratch.y_head,
                    };
                    tracker.record_single(&tap, s_mat);
                }

                group_norm_and_bonus(
                    &scratch.y_head,
                    &scratch.r[off..off + hd],
                    &scratch.k_hat_head,
                    &scratch.v[off..off + hd],
                    &tm.r_k[off..off + hd],
                    &tm.ln_x.weight[off..off + hd],
                    &tm.ln_x.bias[off..off + hd],
                    gn_eps,
                    &mut scratch.rwkv[off..off + hd],
                );
            }
            prof_lap!(wkv7_state_ns, t);

            for c in 0..d {
                scratch.rwkv[c] *= scratch.g_vec[c];
            }
            tm.output
                .matvec_into(&scratch.rwkv, &mut scratch.q_input, &mut scratch.tm_out);
            for c in 0..d {
                scratch.x[c] += scratch.tm_out[c];
            }
            prof_lap!(att_loras_ns, t); // reutilizado aqui como `tm.output (W_o)`

            // 2. Channel-Mixing RWKV-7 (ReLU² com pulo físico de colunas zeradas)
            layer_norm_into(&scratch.x, &block.ln2, eps, &mut scratch.x_ln);
            for c in 0..d {
                scratch.x_shift[c] = scratch.x_ln[c]
                    + block.cm.x_k[c] * (layer_state.prev_x_cm[c] - scratch.x_ln[c]);
            }
            layer_state.prev_x_cm.copy_from_slice(&scratch.x_ln);
            prof_lap!(norms_shift_ns, t);

            match &block.cm.ffn {
                ChannelMixingFfn::Dense {
                    key,
                    value,
                } => {
                    let active_cols = AtomicUsize::new(0);
                    let (used_chunks, key_read_bytes) = {
                        let chunks = key.matvec_fused_chunks(
                            &scratch.x_shift,
                            &mut scratch.q_input,
                            &mut scratch.cm_k,
                            scratch.cm_chunk_rows,
                            &mut scratch.cm_partials,
                            |row0, pre_act, partial| {
                                partial.fill(0.0);
                                let act =
                                    value.accumulate_sparse_relu2_range(row0, pre_act, partial);
                                active_cols.fetch_add(act, Ordering::Relaxed);
                            },
                        );
                        (chunks, key.weight_bytes())
                    };
                    for partial in &scratch.cm_partials[..used_chunks] {
                        for (dst, &v) in scratch.x.iter_mut().zip(partial.iter()) {
                            *dst += v;
                        }
                    }
                    let active = active_cols.load(Ordering::Relaxed);
                    let total_bytes = key.weight_bytes() + value.weight_bytes();
                    let read_bytes =
                        key_read_bytes.saturating_add(active * value.col_stride_bytes());
                    state.total_ffn_cols =
                        state.total_ffn_cols.saturating_add(self.cfg.ffn_dim as u64);
                    state.active_ffn_cols = state.active_ffn_cols.saturating_add(active as u64);
                    state.total_ffn_bytes =
                        state.total_ffn_bytes.saturating_add(total_bytes as u64);
                    state.read_ffn_bytes = state.read_ffn_bytes.saturating_add(read_bytes as u64);
                }
                ChannelMixingFfn::SparseMoe(moe) => {
                    if let Some(ref mut moe_sc) = scratch.moe {
                        let stats = moe.forward_into(
                            &scratch.x_shift,
                            &mut scratch.q_input,
                            moe_sc,
                            &mut scratch.x,
                        );
                        state.total_ffn_cols =
                            state.total_ffn_cols.saturating_add(stats.cols_total as u64);
                        state.active_ffn_cols = state
                            .active_ffn_cols
                            .saturating_add(stats.cols_active as u64);
                        state.total_ffn_bytes = state
                            .total_ffn_bytes
                            .saturating_add(stats.total_weight_bytes as u64);
                        state.read_ffn_bytes =
                            state.read_ffn_bytes.saturating_add(stats.bytes_read as u64);
                    }
                }
            }
            prof_lap!(ffn_value_ns, t); // key_sparse + ReLU² + value esparso (ou CM denso)
        }

        layer_norm_into(&scratch.x, &self.ln_out, eps, &mut scratch.x_out);
        prof_lap!(norms_shift_ns, t);

        #[cfg(feature = "profile-stages")]
        {
            stage_prof::STATS
                .tokens
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            stage_prof::STATS.total_ns.fetch_add(
                t_total.elapsed().as_nanos() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
        }

        Ok(())
    }

    /// Processa 4 tokens consecutivos lendo cada matriz de peso **1 única vez** (`matmul4_into`),
    /// gravando os 4 vetores `x_out` em `out_x_outs` e deixando `state.scratch.x_out` igual ao 4º token.
    ///
    /// # Errors
    ///
    /// Retorna [`LlmError`] se algum `token_id` estiver fora do vocabulário.
    pub fn forward_hidden_chunk4(
        &self,
        token_ids: [usize; 4],
        state: &mut Rwkv7State,
        out_x_outs: [&mut [f32]; 4],
    ) -> Result<(), LlmError> {
        let mut c4_box = state
            .scratch
            .chunk4
            .take()
            .unwrap_or_else(|| Box::new(Rwkv7Chunk4Scratch::new(&self.cfg)));

        let load_res = (|| -> Result<(), LlmError> {
            for (tok_id, dst) in token_ids.into_iter().zip(c4_box.x_emb.iter_mut()) {
                self.emb.lookup_into(tok_id, dst)?;
            }
            Ok(())
        })();

        if let Err(err) = load_res {
            state.scratch.chunk4 = Some(c4_box);
            return Err(err);
        }

        let res = self.forward_from_x_emb_chunk4(&mut c4_box, state, out_x_outs);
        state.scratch.chunk4 = Some(c4_box);
        res
    }

    /// Núcleo em lote de 4 tokens das `n_layers` camadas RWKV-7:
    /// - Todas as projeções lineares pesadas rodam via `matmul4_into` (1 leitura da RAM / 4 tokens).
    /// - O loop WKV7 itera `head` por fora e `t = 0..4` por dentro, mantendo cada matriz `64×64`
    ///   (16 KiB) travada na L1 durante os 4 passos consecutivos.
    fn forward_from_x_emb_chunk4(
        &self,
        c4: &mut Rwkv7Chunk4Scratch,
        state: &mut Rwkv7State,
        out_x_outs: [&mut [f32]; 4],
    ) -> Result<(), LlmError> {
        let d = self.cfg.d_model;
        let eps = self.cfg.layer_norm_eps;
        let gn_eps = self.cfg.group_norm_eps;
        let hd = self.cfg.head_dim;
        if state.probe_control.is_some() {
            state.sync_probe_from_control(self.cfg.n_layers, d / hd.max(1), hd);
        }

        let scratch = &mut state.scratch;
        for (emb, x_dst) in c4.x_emb.iter().zip(c4.x.iter_mut()) {
            layer_norm_into(emb, &self.ln_in, eps, x_dst);
        }

        for (layer_idx, (block, layer_state)) in
            self.blocks.iter().zip(state.layers.iter_mut()).enumerate()
        {
            // 1. Time-Mixing RWKV-7 (LayerNorm + token-shift dos 4 tokens)
            for (x_src, ln_dst) in c4.x.iter().zip(c4.x_ln.iter_mut()) {
                layer_norm_into(x_src, &block.ln1, eps, ln_dst);
            }
            for (c, dst) in c4.dx[0].iter_mut().enumerate() {
                *dst = layer_state.prev_x_tm[c] - c4.x_ln[0][c];
            }
            for t in 1..4 {
                let prev_ln = &c4.x_ln[t - 1];
                let curr_ln = &c4.x_ln[t];
                for (c, dst) in c4.dx[t].iter_mut().enumerate() {
                    *dst = prev_ln[c] - curr_ln[c];
                }
            }
            layer_state.prev_x_tm.copy_from_slice(&c4.x_ln[3]);

            let tm = &block.tm;

            // Pré-quantiza os 4 tokens para `r`, `k`, `v`; `c4.x_shift` retém `shift(x_v)` para `v_res`.
            for t in 0..4 {
                shift_into(&c4.x_ln[t], &c4.dx[t], &tm.x_r, &mut c4.x_shift[t]);
                tm.receptance
                    .prepare_input(&c4.x_shift[t], &mut c4.prep_r[t]);
            }
            for t in 0..4 {
                shift_into(&c4.x_ln[t], &c4.dx[t], &tm.x_k, &mut c4.x_shift[t]);
                tm.key.prepare_input(&c4.x_shift[t], &mut c4.prep_k[t]);
            }
            for t in 0..4 {
                shift_into(&c4.x_ln[t], &c4.dx[t], &tm.x_v, &mut c4.x_shift[t]);
                tm.value.prepare_input(&c4.x_shift[t], &mut c4.prep_v[t]);
            }

            let w_ldim = self.cfg.decay_lora_dim;
            let a_ldim = self.cfg.a_lora_dim;
            let g_ldim = self.cfg.gate_lora_dim;

            // Única barreira Rayon para r, k, v + todos os LoRAs em lote de 4 tokens.
            {
                let x_ln = &c4.x_ln;
                let dx = &c4.dx;
                let x_shift_v = &c4.x_shift;
                let prep_r = &c4.prep_r;
                let prep_k = &c4.prep_k;
                let prep_v = &c4.prep_v;
                let [r0, r1, r2, r3] = &mut c4.r;
                let [k0, k1, k2, k3] = &mut c4.k;
                let [v0, v1, v2, v3] = &mut c4.v;
                let w_logit = &mut c4.w_logit;
                let a_vec = &mut c4.a_vec;
                let g_vec = &mut c4.g_vec;
                let vres_out = &mut c4.tm_out;
                let x_shift_wa = &mut c4.x_shift_wa;
                let x_shift_g = &mut c4.x_shift_g;
                let q_wa = &mut c4.q_wa;
                let q_g = &mut c4.q_g;
                let q_v = &mut c4.q_v;
                let lora_wa = &mut c4.lora_buf;
                let lora_g = &mut c4.lora_g;
                let lora_v = &mut c4.lora_v;

                rayon::scope(|s| {
                    tm.receptance.spawn_matmul4_in_scope(
                        s,
                        [&prep_r[0], &prep_r[1], &prep_r[2], &prep_r[3]],
                        [&mut r0[..], &mut r1[..], &mut r2[..], &mut r3[..]],
                        TM_SCOPE_CHUNK_ROWS,
                    );
                    tm.key.spawn_matmul4_in_scope(
                        s,
                        [&prep_k[0], &prep_k[1], &prep_k[2], &prep_k[3]],
                        [&mut k0[..], &mut k1[..], &mut k2[..], &mut k3[..]],
                        TM_SCOPE_CHUNK_ROWS,
                    );
                    tm.value.spawn_matmul4_in_scope(
                        s,
                        [&prep_v[0], &prep_v[1], &prep_v[2], &prep_v[3]],
                        [&mut v0[..], &mut v1[..], &mut v2[..], &mut v3[..]],
                        TM_SCOPE_CHUNK_ROWS,
                    );

                    // LoRAs `w` + `a` em paralelo com r/k/v
                    s.spawn(move |_| {
                        for t in 0..4 {
                            shift_into(&x_ln[t], &dx[t], &tm.x_w, &mut x_shift_wa[t]);
                        }
                        {
                            let [q0, q1, q2, q3] = &mut *q_wa;
                            let [l0, l1, l2, l3] = &mut *lora_wa;
                            tm.w1.matmul4_serial_into(
                                [
                                    &x_shift_wa[0][..],
                                    &x_shift_wa[1][..],
                                    &x_shift_wa[2][..],
                                    &x_shift_wa[3][..],
                                ],
                                [&mut q0[..], &mut q1[..], &mut q2[..], &mut q3[..]],
                                [
                                    &mut l0[..w_ldim],
                                    &mut l1[..w_ldim],
                                    &mut l2[..w_ldim],
                                    &mut l3[..w_ldim],
                                ],
                            );
                        }
                        for buf in &mut *lora_wa {
                            for val in &mut buf[..w_ldim] {
                                *val = val.tanh();
                            }
                        }
                        {
                            let [q0, q1, q2, q3] = &mut *q_wa;
                            let [w0, w1, w2, w3] = &mut *w_logit;
                            tm.w2.matmul4_serial_into(
                                [
                                    &lora_wa[0][..w_ldim],
                                    &lora_wa[1][..w_ldim],
                                    &lora_wa[2][..w_ldim],
                                    &lora_wa[3][..w_ldim],
                                ],
                                [&mut q0[..], &mut q1[..], &mut q2[..], &mut q3[..]],
                                [&mut w0[..], &mut w1[..], &mut w2[..], &mut w3[..]],
                            );
                        }
                        for w_v in &mut *w_logit {
                            for (dst, &bias) in w_v.iter_mut().zip(tm.w0.iter()) {
                                *dst += bias;
                            }
                        }

                        for t in 0..4 {
                            shift_into(&x_ln[t], &dx[t], &tm.x_a, &mut x_shift_wa[t]);
                        }
                        {
                            let [q0, q1, q2, q3] = &mut *q_wa;
                            let [l0, l1, l2, l3] = &mut *lora_wa;
                            tm.a1.matmul4_serial_into(
                                [
                                    &x_shift_wa[0][..],
                                    &x_shift_wa[1][..],
                                    &x_shift_wa[2][..],
                                    &x_shift_wa[3][..],
                                ],
                                [&mut q0[..], &mut q1[..], &mut q2[..], &mut q3[..]],
                                [
                                    &mut l0[..a_ldim],
                                    &mut l1[..a_ldim],
                                    &mut l2[..a_ldim],
                                    &mut l3[..a_ldim],
                                ],
                            );
                        }
                        {
                            let [q0, q1, q2, q3] = &mut *q_wa;
                            let [a0, a1, a2, a3] = &mut *a_vec;
                            tm.a2.matmul4_serial_into(
                                [
                                    &lora_wa[0][..a_ldim],
                                    &lora_wa[1][..a_ldim],
                                    &lora_wa[2][..a_ldim],
                                    &lora_wa[3][..a_ldim],
                                ],
                                [&mut q0[..], &mut q1[..], &mut q2[..], &mut q3[..]],
                                [&mut a0[..], &mut a1[..], &mut a2[..], &mut a3[..]],
                            );
                        }
                        for a_out in &mut *a_vec {
                            for (dst, &bias) in a_out.iter_mut().zip(tm.a0.iter()) {
                                *dst = sigmoid(bias + *dst);
                            }
                        }
                    });

                    // LoRA `g` em paralelo com r/k/v
                    s.spawn(move |_| {
                        for t in 0..4 {
                            shift_into(&x_ln[t], &dx[t], &tm.x_g, &mut x_shift_g[t]);
                        }
                        {
                            let [q0, q1, q2, q3] = &mut *q_g;
                            let [l0, l1, l2, l3] = &mut *lora_g;
                            tm.g1.matmul4_serial_into(
                                [
                                    &x_shift_g[0][..],
                                    &x_shift_g[1][..],
                                    &x_shift_g[2][..],
                                    &x_shift_g[3][..],
                                ],
                                [&mut q0[..], &mut q1[..], &mut q2[..], &mut q3[..]],
                                [
                                    &mut l0[..g_ldim],
                                    &mut l1[..g_ldim],
                                    &mut l2[..g_ldim],
                                    &mut l3[..g_ldim],
                                ],
                            );
                        }
                        for buf in &mut *lora_g {
                            for val in &mut buf[..g_ldim] {
                                *val = sigmoid(*val);
                            }
                        }
                        {
                            let [q0, q1, q2, q3] = &mut *q_g;
                            let [g0, g1, g2, g3] = &mut *g_vec;
                            tm.g2.matmul4_serial_into(
                                [
                                    &lora_g[0][..g_ldim],
                                    &lora_g[1][..g_ldim],
                                    &lora_g[2][..g_ldim],
                                    &lora_g[3][..g_ldim],
                                ],
                                [&mut q0[..], &mut q1[..], &mut q2[..], &mut q3[..]],
                                [&mut g0[..], &mut g1[..], &mut g2[..], &mut g3[..]],
                            );
                        }
                    });

                    // LoRA `v_res` (camadas > 0) em paralelo com r/k/v
                    if layer_idx > 0
                        && let Some(ref vr) = tm.v_res
                    {
                        let ldim = vr.lora_dim;
                        s.spawn(move |_| {
                            {
                                let [q0, q1, q2, q3] = &mut *q_v;
                                let [l0, l1, l2, l3] = &mut *lora_v;
                                vr.v1.matmul4_serial_into(
                                    [
                                        &x_shift_v[0][..],
                                        &x_shift_v[1][..],
                                        &x_shift_v[2][..],
                                        &x_shift_v[3][..],
                                    ],
                                    [&mut q0[..], &mut q1[..], &mut q2[..], &mut q3[..]],
                                    [
                                        &mut l0[..ldim],
                                        &mut l1[..ldim],
                                        &mut l2[..ldim],
                                        &mut l3[..ldim],
                                    ],
                                );
                            }
                            {
                                let [q0, q1, q2, q3] = &mut *q_v;
                                let [o0, o1, o2, o3] = &mut *vres_out;
                                vr.v2.matmul4_serial_into(
                                    [
                                        &lora_v[0][..ldim],
                                        &lora_v[1][..ldim],
                                        &lora_v[2][..ldim],
                                        &lora_v[3][..ldim],
                                    ],
                                    [&mut q0[..], &mut q1[..], &mut q2[..], &mut q3[..]],
                                    [&mut o0[..], &mut o1[..], &mut o2[..], &mut o3[..]],
                                );
                            }
                        });
                    }
                });
            }

            if layer_idx == 0 {
                for (vf, v_src) in c4.v_first.iter_mut().zip(c4.v.iter()) {
                    vf.copy_from_slice(v_src);
                }
            } else if let Some(ref vr) = tm.v_res {
                for t in 0..4 {
                    for c in 0..d {
                        let gate = sigmoid(vr.v0[c] + c4.tm_out[t][c]);
                        c4.v[t][c] += (c4.v_first[t][c] - c4.v[t][c]) * gate;
                    }
                }
            }

            // Regra Delta WKV7: `head` por fora mantém cada bloco 64×64 (16 KiB) quente na L1 por 4 passos
            let head_mat_len = hd * hd;
            let probe_head = state
                .probe
                .as_ref()
                .and_then(|p| (p.layer_ix() == layer_idx).then_some(p.head_ix()));
            for (head, s_mat) in layer_state
                .state_mat
                .chunks_exact_mut(head_mat_len)
                .enumerate()
            {
                let off = head * hd;

                for t in 0..4 {
                    prepare_head_vectors(
                        &c4.k[t][off..off + hd],
                        &tm.k_k[off..off + hd],
                        &tm.k_a[off..off + hd],
                        &c4.a_vec[t][off..off + hd],
                        &c4.w_logit[t][off..off + hd],
                        &mut scratch.kk_head,
                        &mut scratch.k_hat_head,
                        &mut scratch.w_decay_head,
                    );

                    wkv7_head_step(
                        s_mat,
                        &c4.r[t][off..off + hd],
                        &scratch.w_decay_head,
                        &scratch.k_hat_head,
                        &c4.v[t][off..off + hd],
                        &scratch.kk_head,
                        &c4.a_vec[t][off..off + hd],
                        &mut scratch.ak_head,
                        &mut scratch.y_head,
                    );

                    if probe_head == Some(head)
                        && let Some(tracker) = state.probe.as_mut()
                    {
                        let tap = WkvProbeTap {
                            layer_ix: layer_idx,
                            head_ix: head,
                            r: &c4.r[t][off..off + hd],
                            w_decay: &scratch.w_decay_head,
                            k_hat: &scratch.k_hat_head,
                            v: &c4.v[t][off..off + hd],
                            kk: &scratch.kk_head,
                            a: &c4.a_vec[t][off..off + hd],
                            y_ref: &scratch.y_head,
                        };
                        tracker.record_chunk4(t, &tap, s_mat);
                    }

                    group_norm_and_bonus(
                        &scratch.y_head,
                        &c4.r[t][off..off + hd],
                        &scratch.k_hat_head,
                        &c4.v[t][off..off + hd],
                        &tm.r_k[off..off + hd],
                        &tm.ln_x.weight[off..off + hd],
                        &tm.ln_x.bias[off..off + hd],
                        gn_eps,
                        &mut c4.rwkv[t][off..off + hd],
                    );
                }
            }

            for (rwkv_vec, g_vec) in c4.rwkv.iter_mut().zip(c4.g_vec.iter()) {
                for (dst, &g) in rwkv_vec.iter_mut().zip(g_vec.iter()) {
                    *dst *= g;
                }
            }
            {
                let [q0, q1, q2, q3] = &mut c4.q_input;
                let [o0, o1, o2, o3] = &mut c4.tm_out;
                tm.output.matmul4_into(
                    [
                        &c4.rwkv[0][..],
                        &c4.rwkv[1][..],
                        &c4.rwkv[2][..],
                        &c4.rwkv[3][..],
                    ],
                    [&mut q0[..], &mut q1[..], &mut q2[..], &mut q3[..]],
                    [&mut o0[..], &mut o1[..], &mut o2[..], &mut o3[..]],
                );
            }
            for (x_vec, out_vec) in c4.x.iter_mut().zip(c4.tm_out.iter()) {
                for (dst, &delta) in x_vec.iter_mut().zip(out_vec.iter()) {
                    *dst += delta;
                }
            }

            // 2. Channel-Mixing RWKV-7 (FFN em lote de 4 no `key` + acumulação esparsa no `value`)
            for (x_src, ln_dst) in c4.x.iter().zip(c4.x_ln.iter_mut()) {
                layer_norm_into(x_src, &block.ln2, eps, ln_dst);
            }
            for (c, dst) in c4.x_shift[0].iter_mut().enumerate() {
                *dst = c4.x_ln[0][c] + block.cm.x_k[c] * (layer_state.prev_x_cm[c] - c4.x_ln[0][c]);
            }
            for t in 1..4 {
                let prev_ln = &c4.x_ln[t - 1];
                let curr_ln = &c4.x_ln[t];
                for (c, dst) in c4.x_shift[t].iter_mut().enumerate() {
                    *dst = curr_ln[c] + block.cm.x_k[c] * (prev_ln[c] - curr_ln[c]);
                }
            }
            layer_state.prev_x_cm.copy_from_slice(&c4.x_ln[3]);

            match &block.cm.ffn {
                ChannelMixingFfn::Dense { key, value, .. } => {
                    let active_sum = AtomicUsize::new(0);
                    let unique_cols = AtomicUsize::new(0);
                    let used_chunks = {
                        let [q0, q1, q2, q3] = &mut c4.q_input;
                        let [c0, c1, c2, c3] = &mut c4.cm_k;
                        key.matmul4_fused_chunks(
                            [
                                &c4.x_shift[0][..],
                                &c4.x_shift[1][..],
                                &c4.x_shift[2][..],
                                &c4.x_shift[3][..],
                            ],
                            [&mut q0[..], &mut q1[..], &mut q2[..], &mut q3[..]],
                            [&mut c0[..], &mut c1[..], &mut c2[..], &mut c3[..]],
                            c4.cm_chunk_rows,
                            &mut c4.cm_partials,
                            |row0, pre_acts, partial_x4| {
                                let [p0, p1, p2, p3] = partial_x4;
                                p0.fill(0.0);
                                p1.fill(0.0);
                                p2.fill(0.0);
                                p3.fill(0.0);
                                let (act, uniq) = value.accumulate_sparse_relu2_range_x4(
                                    row0,
                                    pre_acts,
                                    [p0, p1, p2, p3],
                                );
                                active_sum.fetch_add(act, Ordering::Relaxed);
                                unique_cols.fetch_add(uniq, Ordering::Relaxed);
                            },
                        )
                    };
                    for partial_x4 in &c4.cm_partials[..used_chunks] {
                        for (x_vec, p_vec) in c4.x.iter_mut().zip(partial_x4.iter()) {
                            for (dst, &v) in x_vec.iter_mut().zip(p_vec.iter()) {
                                *dst += v;
                            }
                        }
                    }
                    let active_total = active_sum.load(Ordering::Relaxed);
                    let unique_total = unique_cols.load(Ordering::Relaxed);
                    let total_bytes = (key.weight_bytes() + value.weight_bytes()).saturating_mul(4);
                    // `key` foi lida 1x para os 4 tokens; `value` leu 1x cada coluna ativa única.
                    let read_bytes = key
                        .weight_bytes()
                        .saturating_add(unique_total.saturating_mul(value.col_stride_bytes()));
                    state.total_ffn_cols = state
                        .total_ffn_cols
                        .saturating_add((self.cfg.ffn_dim as u64).saturating_mul(4));
                    state.active_ffn_cols =
                        state.active_ffn_cols.saturating_add(active_total as u64);
                    state.total_ffn_bytes =
                        state.total_ffn_bytes.saturating_add(total_bytes as u64);
                    state.read_ffn_bytes = state.read_ffn_bytes.saturating_add(read_bytes as u64);
                }
                ChannelMixingFfn::SparseMoe(moe) => {
                    if let Some(ref mut moe_sc) = scratch.moe {
                        for t in 0..4 {
                            let stats = moe.forward_into(
                                &c4.x_shift[t],
                                &mut c4.q_input[t],
                                moe_sc,
                                &mut c4.x[t],
                            );
                            state.total_ffn_cols =
                                state.total_ffn_cols.saturating_add(stats.cols_total as u64);
                            state.active_ffn_cols = state
                                .active_ffn_cols
                                .saturating_add(stats.cols_active as u64);
                            state.total_ffn_bytes = state
                                .total_ffn_bytes
                                .saturating_add(stats.total_weight_bytes as u64);
                            state.read_ffn_bytes =
                                state.read_ffn_bytes.saturating_add(stats.bytes_read as u64);
                        }
                    }
                }
            }
        }

        for (x_src, out_dst) in c4.x.iter().zip(out_x_outs) {
            layer_norm_into(x_src, &self.ln_out, eps, out_dst);
        }
        // Mantém `state.scratch.x_out` sincronizado com o 4º token (paridade com `forward_hidden`)
        layer_norm_into(&c4.x[3], &self.ln_out, eps, &mut scratch.x_out);
        Ok(())
    }

    /// Avança 1 token e projeta a `head` completa (útil para inspeção e testes).
    ///
    /// # Errors
    ///
    /// Retorna [`LlmError::Inference`] se `token_id` estiver fora do vocabulário.
    pub fn forward_step(
        &self,
        token_id: usize,
        state: &mut Rwkv7State,
    ) -> Result<Vec<f32>, LlmError> {
        self.forward_hidden(token_id, state)?;
        let mut logits = vec![0.0_f32; self.cfg.vocab_size];
        self.head.matvec_into(
            &state.scratch.x_out,
            &mut state.scratch.q_input,
            &mut logits,
        );
        Ok(logits)
    }

    /// Indica se o checkpoint carregado possui a Dual-Head ISA + Entity Pointer ativa.
    #[must_use]
    pub const fn has_isa_head(&self) -> bool {
        self.isa_head.is_some()
    }

    /// Gera uma [`LlmAction`] usando a ISA compacta (Peças A + B + C):
    /// 1) Prefill único do prompt + pooling `e_s` das entidades -> [`NeuralEntityBank`].
    /// 2) Loop guiado pela máquina de estados `isa::expect`, usando `forward_hidden_vec`
    ///    para realimentar a semântica real de cada entidade apontada.
    /// 3) Com `strict_citations = true`, `FactId` inventado ou cláusula não lida não tem logit.
    ///
    /// # Errors
    ///
    /// Retorna [`LlmError`] se a Dual-Head ISA não estiver carregada ou se a decodificação falhar.
    pub fn generate_action_isa(
        &self,
        prompt: &str,
        strict_citations: bool,
    ) -> Result<LlmAction, LlmError> {
        let isa = self.isa_head.as_ref().ok_or(LlmError::InvalidConfig(
            "checkpoint does not contain isa head weights (isa_ptr_dim == 0)",
        ))?;

        let d = self.cfg.d_model;
        let trimmed = prompt.trim();
        let formatted = format!("{trimmed}\nAssistant:");
        let prompt_ids = self.tok_trie.greedy_tokenize(formatted.as_bytes());
        let base_ids = self.tok_trie.greedy_tokenize(trimmed.as_bytes());
        let checkpoint_len = common_prefix_len(&base_ids, &prompt_ids);

        let mut cache = self
            .prefix_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut state = cache
            .working_state
            .take()
            .unwrap_or_else(|| Rwkv7State::new(&self.cfg));

        let cache_hit = !cache.tokens.is_empty()
            && cache.layers_snapshot.is_some()
            && cache.h_prefill.len() == cache.tokens.len().saturating_mul(d)
            && cache.token_byte_ends.len() == cache.tokens.len()
            && prompt_ids.starts_with(&cache.tokens);

        let mut h_prefill = vec![0.0_f32; prompt_ids.len().saturating_mul(d)];
        let mut token_byte_ends = Vec::with_capacity(prompt_ids.len());

        let (reuse_len, mut byte_cursor) = if cache_hit {
            let n = cache.tokens.len();
            if let Some(ref snap) = cache.layers_snapshot {
                copy_layers(&mut state.layers, snap);
            }
            state.total_ffn_cols = 0;
            state.active_ffn_cols = 0;
            state.total_ffn_bytes = 0;
            state.read_ffn_bytes = 0;
            h_prefill[..n * d].copy_from_slice(&cache.h_prefill);
            token_byte_ends.extend_from_slice(&cache.token_byte_ends);
            let cursor = token_byte_ends.last().copied().unwrap_or(0);
            cache.stats.hits = cache.stats.hits.saturating_add(1);
            cache.stats.tokens_reused = cache.stats.tokens_reused.saturating_add(n as u64);
            (n, cursor)
        } else {
            state.reset_recurrent_zero();
            if let Err(err) = self.forward_hidden(self.cfg.bos_token_id, &mut state) {
                cache.working_state = Some(state);
                return Err(err);
            }
            cache.stats.misses = cache.stats.misses.saturating_add(1);
            (0, 0)
        };

        let delta_len = prompt_ids.len().saturating_sub(reuse_len);

        // Segmento 1: até o checkpoint compartilhável entre turnos (em blocos de 4)
        if checkpoint_len > reuse_len {
            if let Err(err) = self.prefill_isa_range(
                &prompt_ids,
                reuse_len,
                checkpoint_len,
                &mut state,
                &mut h_prefill,
                &mut token_byte_ends,
                &mut byte_cursor,
            ) {
                cache.working_state = Some(state);
                return Err(err);
            }

            cache.tokens.clear();
            cache
                .tokens
                .extend_from_slice(&prompt_ids[..checkpoint_len]);
            match cache.layers_snapshot {
                Some(ref mut snap) => copy_layers(snap, &state.layers),
                None => cache.layers_snapshot = Some(state.layers.clone()),
            }
            cache.h_prefill.clear();
            cache
                .h_prefill
                .extend_from_slice(&h_prefill[..checkpoint_len * d]);
            cache.token_byte_ends.clear();
            cache
                .token_byte_ends
                .extend_from_slice(&token_byte_ends[..checkpoint_len]);
        }

        // Segmento 2: sufixo "\nAssistant:" (também em bloco de 4 quando >= 4 tokens)
        let tail_start = checkpoint_len.max(reuse_len);
        if tail_start < prompt_ids.len()
            && let Err(err) = self.prefill_isa_range(
                &prompt_ids,
                tail_start,
                prompt_ids.len(),
                &mut state,
                &mut h_prefill,
                &mut token_byte_ends,
                &mut byte_cursor,
            )
        {
            cache.working_state = Some(state);
            return Err(err);
        }

        cache.stats.tokens_prefilled = cache
            .stats
            .tokens_prefilled
            .saturating_add(delta_len as u64);

        let result = self.decode_isa_after_prefill(
            isa,
            &formatted,
            &h_prefill,
            &token_byte_ends,
            strict_citations,
            &mut state,
            cache_hit,
            reuse_len,
            delta_len,
        );
        cache.working_state = Some(state);
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_isa_range(
        &self,
        prompt_ids: &[TokenId],
        start: usize,
        end: usize,
        state: &mut Rwkv7State,
        h_prefill: &mut [f32],
        token_byte_ends: &mut Vec<usize>,
        byte_cursor: &mut usize,
    ) -> Result<(), LlmError> {
        let d = self.cfg.d_model;
        let mut idx = start;

        while idx + 4 <= end {
            let t0 = usize::try_from(prompt_ids[idx])
                .map_err(|_| LlmError::Inference("prompt token id overflow".to_owned()))?;
            let t1 = usize::try_from(prompt_ids[idx + 1])
                .map_err(|_| LlmError::Inference("prompt token id overflow".to_owned()))?;
            let t2 = usize::try_from(prompt_ids[idx + 2])
                .map_err(|_| LlmError::Inference("prompt token id overflow".to_owned()))?;
            let t3 = usize::try_from(prompt_ids[idx + 3])
                .map_err(|_| LlmError::Inference("prompt token id overflow".to_owned()))?;

            let (s0, rest) = h_prefill[idx * d..(idx + 4) * d].split_at_mut(d);
            let (s1, rest) = rest.split_at_mut(d);
            let (s2, s3) = rest.split_at_mut(d);

            self.forward_hidden_chunk4([t0, t1, t2, t3], state, [s0, s1, s2, s3])?;

            for &tok_id in &prompt_ids[idx..idx + 4] {
                *byte_cursor = byte_cursor.saturating_add(self.tok_trie.token(tok_id).len());
                token_byte_ends.push(*byte_cursor);
            }
            idx += 4;
        }

        while idx < end {
            let tok_id = prompt_ids[idx];
            let id = usize::try_from(tok_id)
                .map_err(|_| LlmError::Inference("prompt token id overflow".to_owned()))?;
            self.forward_hidden(id, state)?;
            h_prefill[idx * d..(idx + 1) * d].copy_from_slice(&state.scratch.x_out);
            *byte_cursor = byte_cursor.saturating_add(self.tok_trie.token(tok_id).len());
            token_byte_ends.push(*byte_cursor);
            idx += 1;
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_isa_after_prefill(
        &self,
        isa: &IsaHeadWeights,
        formatted: &str,
        h_prefill: &[f32],
        token_byte_ends: &[usize],
        strict_citations: bool,
        state: &mut Rwkv7State,
        cache_hit: bool,
        reused_tokens: usize,
        prefilled_tokens: usize,
    ) -> Result<LlmAction, LlmError> {
        let d = self.cfg.d_model;

        // Monta o NeuralEntityBank (Peças B + C)
        let mut bank = NeuralEntityBank::new(isa.ptr_dim);
        let mut pooled_buf = vec![0.0_f32; d];
        for (entity_text, kind) in extract_prompt_entities(formatted) {
            if let Some((t0, t1)) = find_entity_token_span(formatted, &entity_text, token_byte_ends)
            {
                pooled_buf.fill(0.0);
                let inv_len = 1.0 / ((t1 - t0).max(1) as f32);
                for t in t0..t1 {
                    let h_slice = &h_prefill[t * d..(t + 1) * d];
                    for c in 0..d {
                        pooled_buf[c] += h_slice[c] * inv_len;
                    }
                }
                let ptr_key = isa.project_ptr_k(&pooled_buf);
                let _ = bank.upsert(&entity_text, kind, ptr_key);
            }
        }

        let mut syms: Vec<Sym> = Vec::with_capacity(8);
        let mut ptr_q_buf = vec![0.0_f32; isa.ptr_dim];
        let mut fb_vec = vec![0.0_f32; d];
        let mut logits_buf = vec![0.0_f32; self.cfg.vocab_size];

        // 1. Escolhe a operação (`Expect::Op` -> 9 logits)
        let op_idx =
            IsaHeadWeights::argmax_rows(&isa.op_head, ISA_OP_COUNT, d, &state.scratch.x_out);
        let op = Op::ALL[op_idx];
        syms.push(Sym::Op(op));
        self.forward_hidden_vec(&isa.op_emb[op_idx * d..(op_idx + 1) * d], state)?;

        // 2. Decodifica argumentos até `expect(&syms)` voltar para `Expect::Op`
        let mut reflist_items = 0_usize;
        loop {
            let next_exp = expect(&syms)
                .map_err(|err| LlmError::Inference(format!("isa grammar error: {err}")))?;
            match next_exp {
                Expect::Op => break,

                Expect::Num => {
                    let n_idx = IsaHeadWeights::argmax_rows(
                        &isa.num_head,
                        isa.num_vocab,
                        d,
                        &state.scratch.x_out,
                    );
                    let n_u8 = u8::try_from(n_idx).unwrap_or(u8::MAX);
                    syms.push(Sym::Num(n_u8));
                    self.forward_hidden_vec(&isa.num_emb[n_idx * d..(n_idx + 1) * d], state)?;
                }

                Expect::Lit => {
                    let text = if op == Op::ProposeAnswer {
                        // Placeholder: o texto é renderizado depois, a partir do FactId citado.
                        // Mantém o estado recorrente "fechando" o literal, sem tocar na head 65k.
                        self.forward_hidden_vec(
                            &isa.ctl_emb[CTL_LIT_CLOSE * d..(CTL_LIT_CLOSE + 1) * d],
                            state,
                        )?;
                        String::new()
                    } else {
                        self.decode_isa_literal(isa, state, &mut logits_buf)?
                    };
                    syms.push(Sym::Lit(text));
                }

                Expect::Ref | Expect::RefOrEnd => {
                    let filter = SlotFilter::for_op(op, next_exp);
                    let allow_end = next_exp == Expect::RefOrEnd;
                    let allow_lit = filter.allows_literal_fallback(strict_citations);

                    if allow_end && reflist_items >= MAX_ISA_REFLIST_ITEMS {
                        syms.push(Sym::End);
                        self.forward_hidden_vec(
                            &isa.ctl_emb[CTL_END * d..(CTL_END + 1) * d],
                            state,
                        )?;
                        break;
                    }

                    isa.project_ptr_q(&state.scratch.x_out, &mut ptr_q_buf);
                    let best_ptr = bank.argmax_pointer(&ptr_q_buf, filter);
                    let end_score = if allow_end {
                        IsaHeadWeights::dot_row(&isa.ctl_head, CTL_END, d, &state.scratch.x_out)
                    } else {
                        f32::NEG_INFINITY
                    };
                    let lit_score = if allow_lit {
                        IsaHeadWeights::dot_row(
                            &isa.ctl_head,
                            CTL_LIT_OPEN,
                            d,
                            &state.scratch.x_out,
                        )
                    } else {
                        f32::NEG_INFINITY
                    };

                    let ptr_score = best_ptr.map_or(f32::NEG_INFINITY, |(_, s)| s);

                    if allow_end && end_score >= ptr_score && end_score >= lit_score {
                        syms.push(Sym::End);
                        self.forward_hidden_vec(
                            &isa.ctl_emb[CTL_END * d..(CTL_END + 1) * d],
                            state,
                        )?;
                    } else if let Some((slot_id, _)) = best_ptr
                        && ptr_score >= lit_score
                    {
                        syms.push(Sym::Ptr(slot_id));
                        if allow_end {
                            reflist_items = reflist_items.saturating_add(1);
                        }
                        if let Some(entry) = bank.get(slot_id) {
                            isa.build_ptr_feedback(&entry.ptr_key, &mut fb_vec);
                            self.forward_hidden_vec(&fb_vec, state)?;
                        }
                    } else if allow_lit {
                        self.forward_hidden_vec(
                            &isa.ctl_emb[CTL_LIT_OPEN * d..(CTL_LIT_OPEN + 1) * d],
                            state,
                        )?;
                        let text = self.decode_isa_literal(isa, state, &mut logits_buf)?;
                        syms.push(Sym::Lit(text));
                        if allow_end {
                            reflist_items = reflist_items.saturating_add(1);
                        }
                    } else {
                        return Err(LlmError::Inference(
                            "no eligible entity slot available for strict isa pointer".to_owned(),
                        ));
                    }
                }
            }
        }

        let text_bank = bank.to_text_bank();
        let (action, _) = decode_one(&syms, &text_bank)
            .map_err(|err| LlmError::Inference(format!("isa decode failed: {err}")))?;

        tracing::debug!(
            cache_hit,
            reused_tokens,
            prefilled_tokens,
            isa_symbols = syms.len(),
            bank_slots = bank.len(),
            ffn_sparsity_pct = state.ffn_sparsity_ratio() * 100.0,
            isa_text = %crate::isa::to_text(&syms),
            "rwkv-7 goose emitted isa action"
        );

        Ok(LlmAction::from(action))
    }

    fn decode_isa_literal(
        &self,
        isa: &IsaHeadWeights,
        state: &mut Rwkv7State,
        logits_buf: &mut [f32],
    ) -> Result<String, LlmError> {
        let d = self.cfg.d_model;
        let mut lit_tokens: Vec<TokenId> = Vec::with_capacity(32);

        for _ in 0..self.max_new_tokens {
            self.head
                .matvec_into(&state.scratch.x_out, &mut state.scratch.q_input, logits_buf);
            let close_score =
                IsaHeadWeights::dot_row(&isa.ctl_head, CTL_LIT_CLOSE, d, &state.scratch.x_out);

            let mut best_id = self.cfg.eos_token_id;
            let mut best_score = f32::NEG_INFINITY;
            for (idx, &val) in logits_buf.iter().enumerate() {
                if val > best_score {
                    best_score = val;
                    best_id = idx;
                }
            }

            if close_score >= best_score || best_id == self.cfg.eos_token_id {
                break;
            }

            let tok_u32 = TokenId::try_from(best_id)
                .map_err(|_| LlmError::Inference("literal token id exceeds u32".to_owned()))?;
            lit_tokens.push(tok_u32);
            self.forward_hidden(best_id, state)?;
        }

        // Fecha o literal no estado recorrente para o próximo símbolo ISA (ex.: cited_facts)
        self.forward_hidden_vec(
            &isa.ctl_emb[CTL_LIT_CLOSE * d..(CTL_LIT_CLOSE + 1) * d],
            state,
        )?;

        Ok(self.tok_trie.decode_str(&lit_tokens))
    }

    /// Inicia uma sessão de chat contínua com estado recorrente O(1) ancorado em `bos_token_id`.
    /// Se `system_prompt` for fornecido, é absorvido uma única vez no estado inicial.
    ///
    /// # Errors
    ///
    /// Retorna [`LlmError::Inference`] se o prefill inicial falhar.
    pub fn start_chat(
        &self,
        system_prompt: Option<&str>,
    ) -> Result<Rwkv7ChatSession<'_>, LlmError> {
        let mut state = Rwkv7State::new(&self.cfg);
        self.forward_hidden(self.cfg.bos_token_id, &mut state)?;
        let mut total_tokens_seen = 1_usize;

        if let Some(sys) = system_prompt.map(str::trim).filter(|s| !s.is_empty()) {
            let formatted = format!("System: {sys}\n\n");
            let ids = self.tok_trie.greedy_tokenize(formatted.as_bytes());
            for tok in ids {
                let id = usize::try_from(tok)
                    .map_err(|_| LlmError::Inference("system token id overflow".to_owned()))?;
                self.forward_hidden(id, &mut state)?;
                total_tokens_seen = total_tokens_seen.saturating_add(1);
            }
        }
        Ok(Rwkv7ChatSession {
            model: self,
            state,
            logits_buf: vec![0.0_f32; self.cfg.vocab_size].into_boxed_slice(),
            rosa: RosaAutomaton::with_capacity(2048).with_max_window(Some(4096)),
            rng: ChatRng::from_clock(),
            turn_count: 0,
            total_tokens_seen,
            no_think: false,
            ends_with_blank_line: false,
        })
    }

    /// Projeta o estado oculto atual (`state.scratch.x_out`) na `head` completa sem alocar no heap.
    ///
    /// # Errors
    ///
    /// Retorna [`LlmError::InvalidConfig`] se `out_logits.len() != config().vocab_size`.
    pub fn project_head_into(
        &self,
        state: &mut Rwkv7State,
        out_logits: &mut [f32],
    ) -> Result<(), LlmError> {
        if out_logits.len() != self.cfg.vocab_size {
            return Err(LlmError::InvalidConfig(
                "out_logits length must match vocab_size",
            ));
        }
        self.head
            .matvec_into(&state.scratch.x_out, &mut state.scratch.q_input, out_logits);
        Ok(())
    }

    /// Retorna o `TokTrie` carregado para tokenização e decodificação em exemplos e integrações.
    #[must_use]
    pub const fn tok_trie(&self) -> &TokTrie {
        &self.tok_trie
    }

    /// Projeta 4 vetores ocultos pós-`ln_out` (`[d_model]`) em lote via `head.matmul4_into`,
    /// lendo `head.weight` uma única vez (4x menos tráfego de RAM que 4 chamadas separadas).
    ///
    /// # Errors
    /// Retorna [`LlmError::InvalidConfig`] se algum comprimento não bater com `d_model`/`vocab_size`.
    pub fn project_hidden_chunk4_into(
        &self,
        hiddens: [&[f32]; 4],
        out_logits: [&mut [f32]; 4],
    ) -> Result<(), LlmError> {
        let d = self.cfg.d_model;
        let v = self.cfg.vocab_size;
        if hiddens.iter().any(|h| h.len() != d) {
            return Err(LlmError::InvalidConfig("hidden length must match d_model"));
        }
        if out_logits.iter().any(|o| o.len() != v) {
            return Err(LlmError::InvalidConfig(
                "out_logits length must match vocab_size",
            ));
        }
        let mut q_buf = vec![0_i8; d * 4];
        let (q0, rest) = q_buf.split_at_mut(d);
        let (q1, rest) = rest.split_at_mut(d);
        let (q2, q3) = rest.split_at_mut(d);
        self.head
            .matmul4_into(hiddens, [q0, q1, q2, q3], out_logits);
        Ok(())
    }

    /// Projeta a `head` apenas no subconjunto explícito de linhas `rows` (para benchmarks de esparsidade).
    #[must_use]
    pub fn sample_subset_from_hidden(
        &self,
        state: &mut Rwkv7State,
        rows: &[usize],
    ) -> Option<TokenId> {
        self.head
            .argmax_rows(&state.scratch.x_out, rows, &mut state.scratch.q_input)
    }

    /// Estatísticas acumuladas de hits/misses e tokens economizados pelo estado vivo entre turnos.
    #[must_use]
    pub fn prefix_cache_stats(&self) -> PrefixCacheStats {
        self.prefix_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .stats
    }

    /// Limpa o snapshot de prefixo mantido em RAM (forçando prefill frio na próxima chamada).
    pub fn clear_prefix_cache(&self) {
        let mut cache = self
            .prefix_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cache.tokens.clear();
        cache.layers_snapshot = None;
        cache.h_prefill.clear();
        cache.token_byte_ends.clear();
    }
}

fn format_history_prompt(history: &[Message]) -> String {
    let mut out = String::new();
    for msg in history {
        let prefix = match msg.role {
            Role::System => "SYSTEM",
            Role::User => "USER",
            Role::Assistant => "ASSISTANT",
            Role::Tool => "TOOL",
        };
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(prefix);
        out.push_str(": ");
        out.push_str(msg.content.trim());
    }
    out
}

impl ConstrainedLlm for Rwkv7Llm {
    async fn next_action(&self, history: &[Message]) -> Result<LlmAction, LlmPortError> {
        let prompt = format_history_prompt(history);
        self.generate_action_isa(&prompt, true)
            .map_err(|err| LlmPortError::Decoding(err.to_string()))
    }
}

fn parse_vocab_bin(bytes: &[u8], expected_vocab: usize) -> Result<Vec<Vec<u8>>, LlmError> {
    if bytes.len() < 4 {
        return Err(LlmError::ModelLoad("vocab.bin is truncated".to_owned()));
    }
    let count = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    if count != expected_vocab {
        return Err(LlmError::ModelLoad(format!(
            "vocab.bin count ({count}) does not match config.vocab_size ({expected_vocab})"
        )));
    }

    let mut cursor = 4_usize;
    let mut words = Vec::with_capacity(count);
    for _ in 0..count {
        let len_end = cursor
            .checked_add(2)
            .ok_or_else(|| LlmError::ModelLoad("vocab.bin cursor overflow".to_owned()))?;
        let len_slice = bytes
            .get(cursor..len_end)
            .ok_or_else(|| LlmError::ModelLoad("unexpected eof in vocab.bin header".to_owned()))?;
        let tok_len = usize::from(u16::from_le_bytes([len_slice[0], len_slice[1]]));
        cursor = len_end;

        let tok_end = cursor
            .checked_add(tok_len)
            .ok_or_else(|| LlmError::ModelLoad("vocab.bin token length overflow".to_owned()))?;
        let tok_slice = bytes
            .get(cursor..tok_end)
            .ok_or_else(|| LlmError::ModelLoad("unexpected eof in vocab.bin body".to_owned()))?;
        words.push(tok_slice.to_vec());
        cursor = tok_end;
    }

    Ok(words)
}

#[inline]
fn shift_into(x: &[f32], dx: &[f32], factor: &[f32], out: &mut [f32]) {
    for i in 0..x.len() {
        out[i] = x[i] + dx[i] * factor[i];
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn prepare_head_vectors(
    k: &[f32],
    k_k: &[f32],
    k_a: &[f32],
    a: &[f32],
    w_logit: &[f32],
    out_kk: &mut [f32],
    out_k_hat: &mut [f32],
    out_w_decay: &mut [f32],
) {
    let n = k.len();
    let mut norm_sq = 0.0_f32;
    for j in 0..n {
        let kk_raw = k[j] * k_k[j];
        out_kk[j] = kk_raw;
        norm_sq += kk_raw * kk_raw;
        out_k_hat[j] = k[j] * (1.0 + (a[j] - 1.0) * k_a[j]);
        out_w_decay[j] = (NEG_EXP_NEG_HALF * sigmoid(w_logit[j])).exp();
    }
    let inv_norm = 1.0 / norm_sq.sqrt().max(1e-12);
    for val in out_kk.iter_mut() {
        *val *= inv_norm;
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn wkv7_head_step(
    s_mat: &mut [f32],
    r: &[f32],
    w_decay: &[f32],
    k_hat: &[f32],
    v: &[f32],
    kk: &[f32],
    a: &[f32],
    ak_scratch: &mut [f32],
    out_y: &mut [f32],
) {
    let n = r.len();
    if n == 0 {
        return;
    }
    for ((ak, &a_j), &kk_j) in ak_scratch.iter_mut().zip(a).zip(kk) {
        *ak = a_j * kk_j;
    }

    for (i, (row, y_out)) in s_mat.chunks_exact_mut(n).zip(out_y.iter_mut()).enumerate() {
        let sa_i = dot_f32_lanes(row, kk);
        let v_i = v[i];
        let mut y_acc = [0.0_f32; 8];
        let (r_chunks, r_rem) = row.as_chunks_mut::<8>();
        let (w_chunks, w_rem) = w_decay.as_chunks::<8>();
        let (ak_chunks, ak_rem) = ak_scratch.as_chunks::<8>();
        let (kh_chunks, kh_rem) = k_hat.as_chunks::<8>();
        let (q_chunks, q_rem) = r.as_chunks::<8>();

        for ((((rc, wc), akc), khc), qc) in r_chunks
            .iter_mut()
            .zip(w_chunks)
            .zip(ak_chunks)
            .zip(kh_chunks)
            .zip(q_chunks)
        {
            for lane in 0..8 {
                let up = rc[lane].mul_add(wc[lane], v_i * khc[lane] - sa_i * akc[lane]);
                rc[lane] = up;
                y_acc[lane] = up.mul_add(qc[lane], y_acc[lane]);
            }
        }
        let mut y_total: f32 = y_acc.iter().sum();
        for ((((s, &w), &ak), &kh), &q) in r_rem
            .iter_mut()
            .zip(w_rem)
            .zip(ak_rem)
            .zip(kh_rem)
            .zip(q_rem)
        {
            let up = s.mul_add(w, v_i * kh - sa_i * ak);
            *s = up;
            y_total = up.mul_add(q, y_total);
        }
        *y_out = y_total;
    }
}

/// Produto escalar `f32` com 8 acumuladores independentes: permite ao LLVM vetorizar a redução
/// (uma soma sequencial única não é vetorizável sem `-ffast-math`). A ordem de soma difere da
/// versão escalar, então o resultado muda apenas por arredondamento de `f32`.
#[inline]
fn dot_f32_lanes(a: &[f32], b: &[f32]) -> f32 {
    const LANES: usize = 8;
    let mut acc = [0.0_f32; LANES];
    let (a_chunks, a_rem) = a.as_chunks::<LANES>();
    let (b_chunks, b_rem) = b.as_chunks::<LANES>();
    for (ac, bc) in a_chunks.iter().zip(b_chunks) {
        for ((s, &x), &y) in acc.iter_mut().zip(ac).zip(bc) {
            *s += x * y;
        }
    }
    let mut total: f32 = acc.iter().sum();
    for (&x, &y) in a_rem.iter().zip(b_rem) {
        total += x * y;
    }
    total
}

/// Carrega apenas o [`TokTrie`] do vocabulário RWKV World (`vocab.bin`) sem carregar os pesos do modelo.
///
/// # Errors
///
/// Retorna [`LlmError::ModelLoad`] se o arquivo estiver ausente ou corrompido, ou
/// [`LlmError::InvalidConfig`] se `vocab_size` ou `eos_token_id` excederem `u32`.
pub fn load_vocab_trie(
    vocab_path: impl AsRef<Path>,
    eos_token_id: usize,
) -> Result<TokTrie, LlmError> {
    let bytes = std::fs::read(vocab_path.as_ref()).map_err(|err| {
        LlmError::ModelLoad(format!(
            "failed to read '{}': {err}",
            vocab_path.as_ref().display()
        ))
    })?;
    if bytes.len() < 4 {
        return Err(LlmError::ModelLoad("vocab.bin is truncated".to_owned()));
    }
    let count = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    let words = parse_vocab_bin(&bytes, count)?;
    let vocab_u32 =
        u32::try_from(count).map_err(|_| LlmError::InvalidConfig("vocab_size exceeds u32"))?;
    let eos_u32 = TokenId::try_from(eos_token_id)
        .map_err(|_| LlmError::InvalidConfig("eos_token_id exceeds u32"))?;
    Ok(TokTrie::from(&TokRxInfo::new(vocab_u32, eos_u32), &words))
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn group_norm_and_bonus(
    y_head: &[f32],
    r_head: &[f32],
    k_hat_head: &[f32],
    v_head: &[f32],
    r_k_head: &[f32],
    ln_w_head: &[f32],
    ln_b_head: &[f32],
    eps: f32,
    out_head: &mut [f32],
) {
    let n = y_head.len().max(1) as f32;
    let mean = y_head.iter().copied().sum::<f32>() / n;
    let var = y_head
        .iter()
        .map(|&v| {
            let diff = v - mean;
            diff * diff
        })
        .sum::<f32>()
        / n;
    let inv_std = 1.0 / (var + eps).sqrt();

    let mut bonus_scalar = 0.0_f32;
    for j in 0..y_head.len() {
        bonus_scalar += r_head[j] * k_hat_head[j] * r_k_head[j];
    }

    for j in 0..y_head.len() {
        let normed = ((y_head[j] - mean) * inv_std) * ln_w_head[j] + ln_b_head[j];
        out_head[j] = normed + bonus_scalar * v_head[j];
    }
}

fn read_ln(st: &SafeTensors<'_>, prefix: &str, d: usize) -> Result<LayerNormWeights, LlmError> {
    Ok(LayerNormWeights {
        weight: read_f32_boxed(st, &format!("{prefix}.weight"), &[d])?,
        bias: read_f32_boxed(st, &format!("{prefix}.bias"), &[d])?,
    })
}

fn read_f32_boxed(
    st: &SafeTensors<'_>,
    name: &str,
    expected_shape: &[usize],
) -> Result<Box<[f32]>, LlmError> {
    let view = st
        .tensor(name)
        .map_err(|err| LlmError::ModelLoad(format!("missing tensor '{name}': {err}")))?;
    if view.dtype() != Dtype::F32 {
        return Err(LlmError::ModelLoad(format!(
            "tensor '{name}' has dtype {:?}, expected F32",
            view.dtype()
        )));
    }
    if view.shape() != expected_shape {
        return Err(LlmError::ModelLoad(format!(
            "tensor '{name}' has shape {:?}, expected {:?}",
            view.shape(),
            expected_shape
        )));
    }
    let values: Box<[f32]> = view
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();
    Ok(values)
}

#[inline]
fn layer_norm_into(x: &[f32], ln: &LayerNormWeights, eps: f32, out: &mut [f32]) {
    let n = x.len().max(1) as f32;
    let mean = x.iter().copied().sum::<f32>() / n;
    let var = x
        .iter()
        .map(|&v| {
            let diff = v - mean;
            diff * diff
        })
        .sum::<f32>()
        / n;
    let inv_std = 1.0 / (var + eps).sqrt();
    for i in 0..x.len() {
        out[i] = ((x[i] - mean) * inv_std) * ln.weight[i] + ln.bias[i];
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use safetensors::tensor::TensorView;

    use super::*;

    fn to_le_bytes(data: &[f32]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &val in data {
            bytes.extend_from_slice(&val.to_le_bytes());
        }
        bytes
    }

    fn build_minimal_vocab_bin(vocab_size: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(vocab_size * 4);
        out.extend_from_slice(&(vocab_size as u32).to_le_bytes());

        // Token 0 = EOS/BOS (vazio, padrão RWKV World)
        out.extend_from_slice(&0_u16.to_le_bytes());

        // Tokens 1..=256 = todos os 256 bytes individuais (cobertura UTF-8 100%)
        let mut next_id = 1_usize;
        for b in 0_u8..=255_u8 {
            if next_id >= vocab_size {
                break;
            }
            out.extend_from_slice(&1_u16.to_le_bytes());
            out.push(b);
            next_id += 1;
        }

        // Tokens extras
        let mut idx = 0_usize;
        while next_id < vocab_size {
            let s = format!("t{idx}");
            let b = s.as_bytes();
            out.extend_from_slice(&(b.len() as u16).to_le_bytes());
            out.extend_from_slice(b);
            next_id += 1;
            idx += 1;
        }
        out
    }

    fn build_test_rwkv7_model(
        isa_ptr_dim: usize,
        quantize_emb: bool,
    ) -> Result<Rwkv7Llm, Box<dyn std::error::Error>> {
        fn push_f32(
            bufs: &mut Vec<(String, Vec<usize>, Dtype, Vec<u8>)>,
            name: &str,
            shape: Vec<usize>,
            val: f32,
        ) {
            let count: usize = shape.iter().product();
            bufs.push((
                name.to_owned(),
                shape,
                Dtype::F32,
                to_le_bytes(&vec![val; count]),
            ));
        }

        let cfg = Rwkv7Config {
            arch: "rwkv7".to_owned(),
            vocab_size: 260,
            d_model: 8,
            n_layers: 2,
            head_dim: 4,
            ffn_dim: 16,
            decay_lora_dim: 4,
            a_lora_dim: 4,
            v_lora_dim: 4,
            gate_lora_dim: 4,
            bos_token_id: 0,
            eos_token_id: 0,
            layer_norm_eps: 1e-5,
            group_norm_eps: 64e-5,
            vocab_file: "vocab.bin".to_owned(),
            copy_dim: 0,
            isa_ptr_dim,
            isa_num_vocab: 64,
            copy_max_len: 0,
            moe_num_experts: 0,
            moe_top_k: 2,
            moe_neuron_top_k: 0,
        };

        let mut bufs: Vec<(String, Vec<usize>, Dtype, Vec<u8>)> = Vec::new();

        if quantize_emb {
            let q = vec![10_i8.to_ne_bytes()[0]; cfg.vocab_size * cfg.d_model];
            let s = to_le_bytes(&vec![0.01_f32; cfg.vocab_size]);
            bufs.push((
                "emb.weight.q".to_owned(),
                vec![cfg.vocab_size, cfg.d_model],
                Dtype::I8,
                q,
            ));
            bufs.push((
                "emb.weight.scale".to_owned(),
                vec![cfg.vocab_size],
                Dtype::F32,
                s,
            ));
        } else {
            push_f32(
                &mut bufs,
                "emb.weight",
                vec![cfg.vocab_size, cfg.d_model],
                0.1,
            );
        }

        push_f32(&mut bufs, "ln_in.weight", vec![cfg.d_model], 1.0);
        push_f32(&mut bufs, "ln_in.bias", vec![cfg.d_model], 0.0);

        for i in 0..cfg.n_layers {
            let bp = format!("blocks.{i}");
            push_f32(
                &mut bufs,
                &format!("{bp}.ln1.weight"),
                vec![cfg.d_model],
                1.0,
            );
            push_f32(&mut bufs, &format!("{bp}.ln1.bias"), vec![cfg.d_model], 0.0);

            for name in ["x_r", "x_w", "x_k", "x_v", "x_a", "x_g"] {
                push_f32(
                    &mut bufs,
                    &format!("{bp}.tm.{name}"),
                    vec![cfg.d_model],
                    0.5,
                );
            }
            for name in ["receptance", "key", "value", "output"] {
                push_f32(
                    &mut bufs,
                    &format!("{bp}.tm.{name}.weight"),
                    vec![cfg.d_model, cfg.d_model],
                    0.1,
                );
            }

            push_f32(&mut bufs, &format!("{bp}.tm.w0"), vec![cfg.d_model], 0.0);
            push_f32(
                &mut bufs,
                &format!("{bp}.tm.w1.weight"),
                vec![cfg.decay_lora_dim, cfg.d_model],
                0.05,
            );
            push_f32(
                &mut bufs,
                &format!("{bp}.tm.w2.weight"),
                vec![cfg.d_model, cfg.decay_lora_dim],
                0.05,
            );

            push_f32(&mut bufs, &format!("{bp}.tm.a0"), vec![cfg.d_model], 0.0);
            push_f32(
                &mut bufs,
                &format!("{bp}.tm.a1.weight"),
                vec![cfg.a_lora_dim, cfg.d_model],
                0.05,
            );
            push_f32(
                &mut bufs,
                &format!("{bp}.tm.a2.weight"),
                vec![cfg.d_model, cfg.a_lora_dim],
                0.05,
            );

            if i > 0 {
                push_f32(&mut bufs, &format!("{bp}.tm.v0"), vec![cfg.d_model], 0.0);
                push_f32(
                    &mut bufs,
                    &format!("{bp}.tm.v1.weight"),
                    vec![cfg.v_lora_dim, cfg.d_model],
                    0.05,
                );
                push_f32(
                    &mut bufs,
                    &format!("{bp}.tm.v2.weight"),
                    vec![cfg.d_model, cfg.v_lora_dim],
                    0.05,
                );
            }

            push_f32(
                &mut bufs,
                &format!("{bp}.tm.g1.weight"),
                vec![cfg.gate_lora_dim, cfg.d_model],
                0.05,
            );
            push_f32(
                &mut bufs,
                &format!("{bp}.tm.g2.weight"),
                vec![cfg.d_model, cfg.gate_lora_dim],
                0.05,
            );

            push_f32(&mut bufs, &format!("{bp}.tm.k_k"), vec![cfg.d_model], 0.85);
            push_f32(&mut bufs, &format!("{bp}.tm.k_a"), vec![cfg.d_model], 1.0);
            push_f32(&mut bufs, &format!("{bp}.tm.r_k"), vec![cfg.d_model], 0.1);
            push_f32(
                &mut bufs,
                &format!("{bp}.tm.ln_x.weight"),
                vec![cfg.d_model],
                1.0,
            );
            push_f32(
                &mut bufs,
                &format!("{bp}.tm.ln_x.bias"),
                vec![cfg.d_model],
                0.0,
            );

            push_f32(
                &mut bufs,
                &format!("{bp}.ln2.weight"),
                vec![cfg.d_model],
                1.0,
            );
            push_f32(&mut bufs, &format!("{bp}.ln2.bias"), vec![cfg.d_model], 0.0);
            push_f32(&mut bufs, &format!("{bp}.cm.x_k"), vec![cfg.d_model], 0.5);

            // Alterna sinais positivos/negativos em cm.key para exercitar o pulo de zeros do ReLU²
            let mut cm_key_vals = vec![0.0_f32; cfg.ffn_dim * cfg.d_model];
            for row in 0..cfg.ffn_dim {
                let sign = if row % 2 == 0 { 0.1 } else { -0.1 };
                for col in 0..cfg.d_model {
                    cm_key_vals[row * cfg.d_model + col] = sign;
                }
            }
            bufs.push((
                format!("{bp}.cm.key.weight"),
                vec![cfg.ffn_dim, cfg.d_model],
                Dtype::F32,
                to_le_bytes(&cm_key_vals),
            ));
            push_f32(
                &mut bufs,
                &format!("{bp}.cm.value.weight"),
                vec![cfg.d_model, cfg.ffn_dim],
                0.1,
            );
        }

        push_f32(&mut bufs, "ln_out.weight", vec![cfg.d_model], 1.0);
        push_f32(&mut bufs, "ln_out.bias", vec![cfg.d_model], 0.0);
        push_f32(
            &mut bufs,
            "head.weight",
            vec![cfg.vocab_size, cfg.d_model],
            0.1,
        );

        // Dual-Head ISA sintética (verifique se os nomes abaixo batem 1:1 com `IsaHeadWeights::load`)
        if isa_ptr_dim > 0 {
            push_f32(
                &mut bufs,
                "isa.op_head.weight",
                vec![ISA_OP_COUNT, cfg.d_model],
                0.05,
            );
            push_f32(
                &mut bufs,
                "isa.op_emb.weight",
                vec![ISA_OP_COUNT, cfg.d_model],
                0.05,
            );
            push_f32(
                &mut bufs,
                "isa.num_head.weight",
                vec![cfg.isa_num_vocab, cfg.d_model],
                0.05,
            );
            push_f32(
                &mut bufs,
                "isa.num_emb.weight",
                vec![cfg.isa_num_vocab, cfg.d_model],
                0.05,
            );
            push_f32(&mut bufs, "isa.ctl_head.weight", vec![3, cfg.d_model], 0.5);
            push_f32(&mut bufs, "isa.ctl_emb.weight", vec![3, cfg.d_model], 0.05);
            push_f32(
                &mut bufs,
                "isa.ptr_k.weight",
                vec![isa_ptr_dim, cfg.d_model],
                0.05,
            );
            push_f32(
                &mut bufs,
                "isa.ptr_q.weight",
                vec![isa_ptr_dim, cfg.d_model],
                0.05,
            );
            push_f32(
                &mut bufs,
                "isa.ptr_in.weight",
                vec![cfg.d_model, isa_ptr_dim],
                0.05,
            );
            push_f32(&mut bufs, "isa.ptr_tag", vec![cfg.d_model], 0.05);
        }

        let mut views = HashMap::with_capacity(bufs.len());
        for (name, shape, dtype, bytes) in &bufs {
            views.insert(
                name.as_str(),
                TensorView::new(*dtype, shape.clone(), bytes)?,
            );
        }

        let serialized = safetensors::serialize(views, &None)?;
        let vocab_bin = build_minimal_vocab_bin(cfg.vocab_size);
        Ok(Rwkv7Llm::from_parts(cfg, &vocab_bin, &serialized)?)
    }

    #[test]
    fn wkv7_delta_rule_overwrites_existing_key_and_preserves_orthogonal_keys() {
        let mut s_mat = [0.0_f32; 4 * 4];
        let mut ak = [0.0_f32; 4];
        let mut y = [0.0_f32; 4];

        let k1 = [1.0, 0.0, 0.0, 0.0];
        let k2 = [0.0, 1.0, 0.0, 0.0];
        let w_keep = [1.0, 1.0, 1.0, 1.0];
        let a_full = [1.0, 1.0, 1.0, 1.0];

        // Grava k1 -> v1_old e k2 -> v2
        let v1_old = [10.0, 20.0, 30.0, 40.0];
        let v2 = [-3.0, 7.0, 11.0, 13.0];
        wkv7_head_step(
            &mut s_mat, &k1, &w_keep, &k1, &v1_old, &k1, &a_full, &mut ak, &mut y,
        );
        wkv7_head_step(
            &mut s_mat, &k2, &w_keep, &k2, &v2, &k2, &a_full, &mut ak, &mut y,
        );

        // Sobrescreve k1 -> v1_new e consulta k1
        let v1_new = [99.0, -5.0, 1.0, 2.0];
        wkv7_head_step(
            &mut s_mat, &k1, &w_keep, &k1, &v1_new, &k1, &a_full, &mut ak, &mut y,
        );
        for (got, want) in y.iter().zip(v1_new.iter()) {
            assert!(
                (got - want).abs() < 1e-4,
                "k1 overwrite mismatch: {got} vs {want}"
            );
        }

        // Consulta k2 (sem gravar nada novo: a=0, k_hat=0) -> deve preservar v2 intacto!
        let zero = [0.0; 4];
        wkv7_head_step(
            &mut s_mat, &k2, &w_keep, &zero, &zero, &zero, &zero, &mut ak, &mut y,
        );
        for (got, want) in y.iter().zip(v2.iter()) {
            assert!((got - want).abs() < 1e-4, "k2 corrupted: {got} vs {want}");
        }
    }

    #[test]
    fn wkv7_head_step_64_matches_scalar_reference() {
        // n = 64 exercita o caminho de 8 lanes (o teste acima usa n = 4, só o resto escalar).
        let n = 64_usize;
        let wave = |seed: f32, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|i| ((i as f32) * 0.37 + seed).sin() * scale)
                .collect()
        };
        let r = wave(0.1, 1.0);
        let w_decay: Vec<f32> = wave(0.2, 0.2).iter().map(|v| 0.8 + v).collect();
        let k_hat = wave(0.3, 0.5);
        let v = wave(0.4, 1.0);
        let kk = wave(0.5, 0.125);
        let a: Vec<f32> = wave(0.6, 0.4).iter().map(|v| 0.5 + v).collect();

        let init: Vec<f32> = (0..n * n)
            .map(|i| ((i as f32) * 0.011).cos() * 0.3)
            .collect();
        let mut s_fast = init.clone();
        let mut s_ref = init;
        let mut ak = vec![0.0_f32; n];
        let mut y_fast = vec![0.0_f32; n];
        wkv7_head_step(
            &mut s_fast,
            &r,
            &w_decay,
            &k_hat,
            &v,
            &kk,
            &a,
            &mut ak,
            &mut y_fast,
        );

        // Referência escalar ingênua (ordem de soma sequencial).
        let mut y_ref = vec![0.0_f32; n];
        for i in 0..n {
            let mut sa = 0.0_f32;
            for j in 0..n {
                sa += s_ref[i * n + j] * kk[j];
            }
            let mut y_i = 0.0_f32;
            for j in 0..n {
                let up = s_ref[i * n + j] * w_decay[j] - sa * (a[j] * kk[j]) + v[i] * k_hat[j];
                s_ref[i * n + j] = up;
                y_i += up * r[j];
            }
            y_ref[i] = y_i;
        }

        for (got, want) in y_fast.iter().zip(&y_ref) {
            assert!((got - want).abs() < 1e-3, "y: {got} vs {want}");
        }
        for (got, want) in s_fast.iter().zip(&s_ref) {
            assert!((got - want).abs() < 1e-4, "state: {got} vs {want}");
        }
    }

    #[test]
    fn sparse_col_matrix_skips_zero_activations_and_matches_dense()
    -> Result<(), Box<dyn std::error::Error>> {
        let dense = [1.0_f32, 2.0, 3.0, 4.0, -1.0, 0.5, -2.0, 3.0];
        let sparse = SparseColQuantizedMatrix::from_row_major_f32(&dense, 2, 4)?;
        let act = [0.0_f32, 2.0, 0.0, 0.5];
        let mut out = [0.0_f32; 2];

        let active = sparse.accumulate_sparse(&act, &mut out);
        assert_eq!(active, 2);
        assert!((out[0] - 6.0).abs() < 0.15, "got {}", out[0]);
        assert!((out[1] - 2.5).abs() < 0.15, "got {}", out[1]);
        Ok(())
    }

    #[test]
    fn rwkv7_runs_constant_o1_state_with_both_f32_and_i8_embeddings()
    -> Result<(), Box<dyn std::error::Error>> {
        for quantize_emb in [false, true] {
            let model = build_test_rwkv7_model(0, quantize_emb)?;
            let mut state = Rwkv7State::new(model.config());
            let initial_bytes = state.state_bytes();

            for step in 0..50_usize {
                let tok = 1 + (step % 250);
                let logits = model.forward_step(tok, &mut state)?;
                assert_eq!(logits.len(), model.config().vocab_size);
                assert!(logits.iter().all(|v| v.is_finite()));
            }

            assert_eq!(state.state_bytes(), initial_bytes);
            assert!(state.total_ffn_cols > 0);
            // Metade das linhas de cm.key foi inicializada negativa -> esparsidade > 0%
            assert!(state.ffn_sparsity_ratio() > 0.0);
        }
        Ok(())
    }

    #[test]
    fn rwkv7_chat_session_keeps_constant_state_across_turns_and_resets()
    -> Result<(), Box<dyn std::error::Error>> {
        let model = build_test_rwkv7_model(0, true)?;
        let mut session = model.start_chat(Some("Voce e um assistente tecnico."))?;
        let state_bytes_initial = session.state_bytes();
        let tokens_after_sys = session.total_tokens_seen();
        assert!(tokens_after_sys > 1);

        let sampling = ChatSamplingConfig {
            temperature: 0.0,
            top_p: 1.0,
            presence_penalty: 0.2,
            max_new_tokens: 6,
        };

        let mut streamed = String::new();
        let stats1 = session.send_message_streaming("Olá mundo!", sampling, |chunk| {
            streamed.push_str(chunk);
        })?;
        assert_eq!(stats1.state_bytes, state_bytes_initial);
        assert!(stats1.prompt_tokens > 0);
        assert!(session.total_tokens_seen() > tokens_after_sys);

        let stats2 = session.send_message_streaming("Segunda pergunta.", sampling, |_| {})?;
        assert_eq!(stats2.state_bytes, state_bytes_initial);

        session.reset(Some("Novo sistema"))?;
        assert_eq!(session.state_bytes(), state_bytes_initial);
        assert!(
            session.total_tokens_seen()
                < tokens_after_sys + stats1.prompt_tokens + stats2.prompt_tokens
        );
        Ok(())
    }

    #[test]
    fn rwkv7_rejects_invalid_vocab_and_out_of_range_token() -> Result<(), Box<dyn std::error::Error>>
    {
        let model = build_test_rwkv7_model(0, false)?;
        let mut state = Rwkv7State::new(model.config());

        let err = model.forward_hidden(999_999, &mut state);
        assert!(matches!(err, Err(LlmError::Inference(_))));

        let bad_vocab = parse_vocab_bin(&[1, 0], 260);
        assert!(matches!(bad_vocab, Err(LlmError::ModelLoad(_))));

        let mut wrong_logits = vec![0.0_f32; 4];
        let head_err = model.project_head_into(&mut state, &mut wrong_logits);
        assert!(matches!(head_err, Err(LlmError::InvalidConfig(_))));
        Ok(())
    }

    #[test]
    fn prefix_cache_reuses_multiturn_state_bit_exactly_and_resets_on_new_prompt()
    -> Result<(), Box<dyn std::error::Error>> {
        let model = build_test_rwkv7_model(4, true)?.with_max_new_tokens(8);
        let turn0 = "USER: Qual o preco_mensal de plano_enterprise?\n";
        let turn1 = "USER: Qual o preco_mensal de plano_enterprise?\nTOOL: {\"status\":\"found\",\"id\":\"fact-1\"}\n";
        let other = "USER: Outra conversa completamente diferente.\n";

        // 1. Turno 0: miss + grava snapshot do prefixo
        let _ = model.generate_action_isa(turn0, false)?;
        let st0 = model.prefix_cache_stats();
        assert_eq!(st0.misses, 1);
        assert_eq!(st0.hits, 0);
        assert!(st0.tokens_prefilled > 0);

        // 2. Turno 1 (extensão do turno 0): hit reutilizando todos os tokens do turno 0
        let warm_res = model.generate_action_isa(turn1, false)?;
        let st1 = model.prefix_cache_stats();
        assert_eq!(st1.hits, 1);
        assert!(
            st1.tokens_reused >= 20,
            "expected reused tokens, got {}",
            st1.tokens_reused
        );

        // 3. Paridade exata com prefill frio do turno 1
        model.clear_prefix_cache();
        let cold_res = model.generate_action_isa(turn1, false)?;
        assert_eq!(warm_res, cold_res);

        // 4. Novo prompt independente: invalida automaticamente sem vazar estado
        let _ = model.generate_action_isa(other, false)?;
        let st2 = model.prefix_cache_stats();
        assert_eq!(st2.misses, 3);
        Ok(())
    }

    #[test]
    fn forward_hidden_chunk4_matches_sequential_forward_hidden_and_state()
    -> Result<(), Box<dyn std::error::Error>> {
        let model = build_test_rwkv7_model(4, false)?;
        let d = model.cfg.d_model;
        let tokens = [3_usize, 11, 27, 5, 42, 19, 8, 31];

        // 1. Referência sequencial (1 token por vez)
        let mut state_seq = Rwkv7State::new(&model.cfg);
        model.forward_hidden(model.cfg.bos_token_id, &mut state_seq)?;
        let mut seq_outs = Vec::with_capacity(tokens.len());
        for &tok in &tokens {
            model.forward_hidden(tok, &mut state_seq)?;
            seq_outs.push(state_seq.scratch.x_out.to_vec());
        }

        // 2. Prefill em blocos de 4 (`forward_hidden_chunk4`)
        let mut state_c4 = Rwkv7State::new(&model.cfg);
        model.forward_hidden(model.cfg.bos_token_id, &mut state_c4)?;
        let mut c4_flat = vec![0.0_f32; tokens.len() * d];
        for chunk_idx in 0..2 {
            let base = chunk_idx * 4;
            let ids = [
                tokens[base],
                tokens[base + 1],
                tokens[base + 2],
                tokens[base + 3],
            ];
            let (s0, rest) = c4_flat[base * d..(base + 4) * d].split_at_mut(d);
            let (s1, rest) = rest.split_at_mut(d);
            let (s2, s3) = rest.split_at_mut(d);
            model.forward_hidden_chunk4(ids, &mut state_c4, [s0, s1, s2, s3])?;
        }

        // Todos os 8 `x_out` devem bater
        for (idx, expected) in seq_outs.iter().enumerate() {
            let got = &c4_flat[idx * d..(idx + 1) * d];
            for (c, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
                assert!(
                    (g - e).abs() < 1e-4,
                    "token {idx} dim {c}: chunk4={g} vs seq={e}"
                );
            }
        }

        // `scratch.x_out` final deve bater com o último token
        for (c, (&g, &e)) in state_c4
            .scratch
            .x_out
            .iter()
            .zip(state_seq.scratch.x_out.iter())
            .enumerate()
        {
            assert!((g - e).abs() < 1e-4, "final x_out dim {c}: {g} vs {e}");
        }

        // Todos os estados recorrentes das camadas devem bater
        for (l, (lc4, lseq)) in state_c4
            .layers
            .iter()
            .zip(state_seq.layers.iter())
            .enumerate()
        {
            for (i, (g, e)) in lc4.state_mat.iter().zip(lseq.state_mat.iter()).enumerate() {
                assert!((g - e).abs() < 1e-4, "layer {l} state_mat[{i}]: {g} vs {e}");
            }
            for (i, (&g, &e)) in lc4.prev_x_tm.iter().zip(lseq.prev_x_tm.iter()).enumerate() {
                assert!((g - e).abs() < 1e-4, "layer {l} prev_x_tm[{i}]: {g} vs {e}");
            }
            for (i, (&g, &e)) in lc4.prev_x_cm.iter().zip(lseq.prev_x_cm.iter()).enumerate() {
                assert!((g - e).abs() < 1e-4, "layer {l} prev_x_cm[{i}]: {g} vs {e}");
            }
        }
        Ok(())
    }

    #[test]
    fn load_resolved_respects_explicit_quant_policy() -> Result<(), Box<dyn std::error::Error>> {
        use ns_core::models::{ModelChatDefaults, ModelInfo};
        use std::sync::atomic::{AtomicU64, Ordering};

        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "ns_llm_resolved_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;

        // Reaproveita um modelo mínimo serializado em disco
        let base = build_test_rwkv7_model(0, false)?;
        let cfg = base.config().clone();
        let vocab_bin = build_minimal_vocab_bin(cfg.vocab_size);

        // Cria tensores mínimos válidos para `load_resolved`
        let mut bufs: Vec<(String, Vec<usize>, Dtype, Vec<u8>)> = Vec::new();
        let mut push = |name: &str, shape: Vec<usize>, val: f32| {
            let count: usize = shape.iter().product();
            bufs.push((
                name.to_owned(),
                shape,
                Dtype::F32,
                to_le_bytes(&vec![val; count]),
            ));
        };
        push("emb.weight", vec![cfg.vocab_size, cfg.d_model], 0.1);
        push("ln_in.weight", vec![cfg.d_model], 1.0);
        push("ln_in.bias", vec![cfg.d_model], 0.0);
        for i in 0..cfg.n_layers {
            let bp = format!("blocks.{i}");
            push(&format!("{bp}.ln1.weight"), vec![cfg.d_model], 1.0);
            push(&format!("{bp}.ln1.bias"), vec![cfg.d_model], 0.0);
            for s in ["x_r", "x_w", "x_k", "x_v", "x_a", "x_g"] {
                push(&format!("{bp}.tm.{s}"), vec![cfg.d_model], 0.5);
            }
            for p in ["receptance", "key", "value", "output"] {
                push(
                    &format!("{bp}.tm.{p}.weight"),
                    vec![cfg.d_model, cfg.d_model],
                    0.1,
                );
            }
            push(&format!("{bp}.tm.w0"), vec![cfg.d_model], 0.0);
            push(
                &format!("{bp}.tm.w1.weight"),
                vec![cfg.decay_lora_dim, cfg.d_model],
                0.05,
            );
            push(
                &format!("{bp}.tm.w2.weight"),
                vec![cfg.d_model, cfg.decay_lora_dim],
                0.05,
            );
            push(&format!("{bp}.tm.a0"), vec![cfg.d_model], 0.0);
            push(
                &format!("{bp}.tm.a1.weight"),
                vec![cfg.a_lora_dim, cfg.d_model],
                0.05,
            );
            push(
                &format!("{bp}.tm.a2.weight"),
                vec![cfg.d_model, cfg.a_lora_dim],
                0.05,
            );
            if i > 0 {
                push(&format!("{bp}.tm.v0"), vec![cfg.d_model], 0.0);
                push(
                    &format!("{bp}.tm.v1.weight"),
                    vec![cfg.v_lora_dim, cfg.d_model],
                    0.05,
                );
                push(
                    &format!("{bp}.tm.v2.weight"),
                    vec![cfg.d_model, cfg.v_lora_dim],
                    0.05,
                );
            }
            push(
                &format!("{bp}.tm.g1.weight"),
                vec![cfg.gate_lora_dim, cfg.d_model],
                0.05,
            );
            push(
                &format!("{bp}.tm.g2.weight"),
                vec![cfg.d_model, cfg.gate_lora_dim],
                0.05,
            );
            push(&format!("{bp}.tm.k_k"), vec![cfg.d_model], 0.85);
            push(&format!("{bp}.tm.k_a"), vec![cfg.d_model], 1.0);
            push(&format!("{bp}.tm.r_k"), vec![cfg.d_model], 0.1);
            push(&format!("{bp}.tm.ln_x.weight"), vec![cfg.d_model], 1.0);
            push(&format!("{bp}.tm.ln_x.bias"), vec![cfg.d_model], 0.0);
            push(&format!("{bp}.ln2.weight"), vec![cfg.d_model], 1.0);
            push(&format!("{bp}.ln2.bias"), vec![cfg.d_model], 0.0);
            push(&format!("{bp}.cm.x_k"), vec![cfg.d_model], 0.5);
            push(
                &format!("{bp}.cm.key.weight"),
                vec![cfg.ffn_dim, cfg.d_model],
                0.1,
            );
            push(
                &format!("{bp}.cm.value.weight"),
                vec![cfg.d_model, cfg.ffn_dim],
                0.1,
            );
        }
        push("ln_out.weight", vec![cfg.d_model], 1.0);
        push("ln_out.bias", vec![cfg.d_model], 0.0);
        push("head.weight", vec![cfg.vocab_size, cfg.d_model], 0.1);

        let mut views = HashMap::with_capacity(bufs.len());
        for (name, shape, dtype, bytes) in &bufs {
            views.insert(
                name.as_str(),
                TensorView::new(*dtype, shape.clone(), bytes)?,
            );
        }
        std::fs::write(dir.join("config.json"), serde_json::to_string(&cfg)?)?;
        std::fs::write(dir.join(&cfg.vocab_file), &vocab_bin)?;
        std::fs::write(
            dir.join("model.safetensors"),
            safetensors::serialize(views, &None)?,
        )?;

        let info = ModelInfo::inspect(&dir)?;
        let make_resolved = |quant| ResolvedModel {
            name: "test".to_owned(),
            label: "Test".to_owned(),
            dir: dir.clone(),
            quant: Some(quant),
            chat: ModelChatDefaults::default(),
            info: info.clone(),
        };

        let w8 = Rwkv7Llm::load_resolved(&make_resolved(QuantChoice::W8))?;
        let q4 = Rwkv7Llm::load_resolved(&make_resolved(QuantChoice::Q4All))?;
        assert_eq!(w8.head.format(), QuantFormat::W8);
        assert_eq!(q4.head.format(), QuantFormat::Q4);

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn fused_channel_mixing_matches_unfused_reference_for_w8_and_q4()
    -> Result<(), Box<dyn std::error::Error>> {
        use crate::quant::QuantFormat;

        let d = 768_usize;
        let ffn = 1024_usize; // 768 * 1024 = 786k >= PARALLEL_MATVEC_MIN_MACS (exercita Rayon)
        let mut key_w = Vec::with_capacity(ffn * d);
        for r in 0..ffn {
            let sign = if r % 4 == 0 { 1.0_f32 } else { -1.0_f32 };
            for c in 0..d {
                key_w.push((((r * 17 + c * 11) % 59) as f32 - 20.0) * 0.01 * sign);
            }
        }
        let mut val_w = Vec::with_capacity(d * ffn);
        for r in 0..d {
            for c in 0..ffn {
                val_w.push((((r * 13 + c * 7) % 47) as f32 - 23.0) * 0.015);
            }
        }
        let value = SparseColQuantizedMatrix::from_row_major_f32(&val_w, d, ffn)?;

        let xs: [Vec<f32>; 4] = std::array::from_fn(|k| {
            (0..d)
                .map(|i| (((i * (19 + k * 5) + k * 7) % 43) as f32 - 21.0) * 0.04)
                .collect()
        });

        for fmt in [QuantFormat::W8, QuantFormat::Q4] {
            let key = QuantizedMatrix::from_f32_with_format(&key_w, ffn, d, fmt)?;

            // Referência não fundida (4 tokens separados)
            let mut ref_outs = vec![vec![0.0_f32; d]; 4];
            let mut ref_active = [0_usize; 4];
            let mut q_buf = vec![0_i8; d];
            let mut cm_k = vec![0.0_f32; ffn];
            for k in 0..4 {
                key.matvec_into(&xs[k], &mut q_buf, &mut cm_k);
                for v in &mut cm_k {
                    let r = v.max(0.0);
                    *v = r * r;
                }
                ref_active[k] = value.accumulate_sparse(&cm_k, &mut ref_outs[k]);
            }

            // 1) Fundido 1 token (`matvec_fused_chunks`)
            let chunk_rows = 256_usize;
            let n_chunks = ffn.div_ceil(chunk_rows);
            let mut partials1: Box<[Box<[f32]>]> = (0..n_chunks)
                .map(|_| vec![0.0_f32; d].into_boxed_slice())
                .collect();
            let act1 = AtomicUsize::new(0);
            let used1 = key.matvec_fused_chunks(
                &xs[0],
                &mut q_buf,
                &mut cm_k,
                chunk_rows,
                &mut partials1,
                |row0, pre_act, partial| {
                    partial.fill(0.0);
                    act1.fetch_add(
                        value.accumulate_sparse_relu2_range(row0, pre_act, partial),
                        Ordering::Relaxed,
                    );
                },
            );
            let mut got1 = vec![0.0_f32; d];
            for p in &partials1[..used1] {
                for (dst, &v) in got1.iter_mut().zip(p.iter()) {
                    *dst += v;
                }
            }
            assert_eq!(act1.load(Ordering::Relaxed), ref_active[0]);
            for (i, (&g, &e)) in got1.iter().zip(&ref_outs[0]).enumerate() {
                assert!((g - e).abs() < 1e-3, "{fmt:?} fused1[{i}]: {g} vs {e}");
            }

            // 2) Fundido 4 tokens (`matmul4_fused_chunks`)
            let mut q4: [Vec<i8>; 4] = std::array::from_fn(|_| vec![0_i8; d]);
            let mut cm4: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0_f32; ffn]);
            let mut partials4: Box<[[Box<[f32]>; 4]]> = (0..n_chunks)
                .map(|_| std::array::from_fn(|_| vec![0.0_f32; d].into_boxed_slice()))
                .collect();
            let act4 = AtomicUsize::new(0);
            let [qb0, qb1, qb2, qb3] = &mut q4;
            let [ck0, ck1, ck2, ck3] = &mut cm4;
            let used4 = key.matmul4_fused_chunks(
                [&xs[0], &xs[1], &xs[2], &xs[3]],
                [qb0, qb1, qb2, qb3],
                [ck0, ck1, ck2, ck3],
                chunk_rows,
                &mut partials4,
                |row0, pre_acts, partial_x4| {
                    let [p0, p1, p2, p3] = partial_x4;
                    p0.fill(0.0);
                    p1.fill(0.0);
                    p2.fill(0.0);
                    p3.fill(0.0);
                    let (act, _) =
                        value.accumulate_sparse_relu2_range_x4(row0, pre_acts, [p0, p1, p2, p3]);
                    act4.fetch_add(act, Ordering::Relaxed);
                },
            );
            let mut got4 = vec![vec![0.0_f32; d]; 4];
            for p_x4 in &partials4[..used4] {
                for (dst_vec, p_vec) in got4.iter_mut().zip(p_x4.iter()) {
                    for (dst, &v) in dst_vec.iter_mut().zip(p_vec.iter()) {
                        *dst += v;
                    }
                }
            }
            assert_eq!(
                act4.load(Ordering::Relaxed),
                ref_active.iter().sum::<usize>()
            );
            for k in 0..4 {
                for (i, (&g, &e)) in got4[k].iter().zip(&ref_outs[k]).enumerate() {
                    assert!((g - e).abs() < 1e-3, "{fmt:?} fused4[{k}][{i}]: {g} vs {e}");
                }
            }
        }
        Ok(())
    }
}
