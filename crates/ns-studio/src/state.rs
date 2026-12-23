use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::time::Duration;

use gpui_kit::component::{
    ActiveTheme as _, Disableable as _, Sizable as _, StyledExt as _, Theme, ThemeMode,
    button::{Button, ButtonVariants as _},
    h_flex,
    input::{InputEvent, InputState},
    switch::Switch,
    v_flex,
};
use gpui_kit::*;
use ns_llm::telemetry::{LiveStepSnapshot, TokenOrigin};
use ns_llm::wkv_probe::{FixedFormat, ProbeControl};

use crate::engine::{EngineCommand, EngineEvent, spawn_engine};

const MAX_TRACE_TOKENS: usize = 96;
const MAX_TPS_SAMPLES: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewMode {
    Chat,
    Split,
    XRay,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeatmapMetric {
    Delta,
    Energy,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MessageRole {
    User,
    Assistant,
    System,
}

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub id: u64,
    pub role: MessageRole,
    pub content: String,
    pub meta: Option<String>,
}

#[derive(Debug, Clone)]
pub struct TokenTraceItem {
    pub id: u64,
    pub text: String,
    pub origin: TokenOrigin,
}

#[derive(Debug, Clone, Copy)]
pub struct TpsSample {
    pub tps: f64,
    pub origin: TokenOrigin,
}

#[derive(Debug, Clone)]
pub struct ModelInfo {
    pub model_path: String,
    pub load_ms: f64,
    pub weight_bytes: usize,
    pub state_bytes: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub d_model: usize,
}

pub struct StudioView {
    pub input: Entity<InputState>,
    pub chat_scroll: ScrollHandle,
    pub messages: Vec<ChatMessage>,
    pub next_msg_id: u64,
    pub next_tok_id: u64,
    pub view_mode: ViewMode,
    pub heatmap_metric: HeatmapMetric,
    pub probe_control: ProbeControl,
    pub no_think: bool,
    pub greedy: bool,
    pub dark_mode: bool,
    pub is_loading: bool,
    pub is_generating: bool,
    pub is_stopping: bool,
    pub status_text: String,
    pub model_info: Option<ModelInfo>,
    pub latest_snapshot: Option<LiveStepSnapshot>,
    pub token_trace: VecDeque<TokenTraceItem>,
    pub tps_history: VecDeque<TpsSample>,
    pub rosa_accepted_turn: usize,
    pub normal_steps_turn: usize,
    pub last_ffn_sparsity: Option<f64>,
    pub total_tokens_seen: usize,
    cmd_tx: Sender<EngineCommand>,
    evt_rx: Receiver<EngineEvent>,
    cancel_flag: Arc<AtomicBool>,
    telemetry_active: Arc<AtomicBool>,
    probe_control_atomic: Arc<AtomicU32>,
    _subscriptions: Vec<Subscription>,
    _poll_task: Task<()>,
}

impl StudioView {
    pub fn new(model_dir: String, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let input = cx.new(|cx| {
            InputState::new(window, cx).placeholder("Digite uma mensagem e pressione Enter...")
        });

        let initial_mode = ViewMode::Chat;
        let initial_probe = ProbeControl::new(true, FixedFormat::Q4f12, 0, 0, 0);
        let telemetry_on = !matches!(initial_mode, ViewMode::Chat);
        let handle = spawn_engine(
            model_dir.clone(),
            telemetry_on,
            initial_probe.with_enabled(initial_probe.is_enabled() && telemetry_on),
        );

        let sub = cx.subscribe_in(&input, window, |this, _, event, window, cx| {
            if matches!(event, InputEvent::PressEnter { .. }) {
                this.submit_prompt(window, cx);
            }
        });

        let poll_task = cx.spawn(async move |this, cx: &mut AsyncApp| {
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(16))
                    .await;
                let alive = this.update(cx, |view, cx| {
                    view.drain_engine_events(cx);
                });
                if alive.is_err() {
                    break;
                }
            }
        });

        Self {
            input,
            chat_scroll: ScrollHandle::new(),
            messages: Vec::new(),
            next_msg_id: 1,
            next_tok_id: 1,
            view_mode: initial_mode,
            heatmap_metric: HeatmapMetric::Delta,
            probe_control: initial_probe,
            no_think: true,
            greedy: false,
            dark_mode: true,
            is_loading: true,
            is_generating: false,
            is_stopping: false,
            status_text: format!("Carregando {model_dir}..."),
            model_info: None,
            latest_snapshot: None,
            token_trace: VecDeque::with_capacity(MAX_TRACE_TOKENS),
            tps_history: VecDeque::with_capacity(MAX_TPS_SAMPLES),
            rosa_accepted_turn: 0,
            normal_steps_turn: 0,
            last_ffn_sparsity: None,
            total_tokens_seen: 0,
            cmd_tx: handle.tx,
            evt_rx: handle.rx,
            cancel_flag: handle.cancel,
            telemetry_active: handle.telemetry_active,
            probe_control_atomic: handle.probe_control,
            _subscriptions: vec![sub],
            _poll_task: poll_task,
        }
    }

    fn alloc_msg_id(&mut self) -> u64 {
        let id = self.next_msg_id;
        self.next_msg_id = self.next_msg_id.saturating_add(1);
        id
    }

    pub fn set_view_mode(&mut self, mode: ViewMode, cx: &mut Context<Self>) {
        self.view_mode = mode;
        self.telemetry_active
            .store(!matches!(mode, ViewMode::Chat), Ordering::Relaxed);
        self.sync_probe_atomic();
        cx.notify();
    }

    pub fn submit_prompt(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.is_loading || self.is_generating {
            return;
        }
        let prompt = self.input.read(cx).value().to_string();
        let trimmed = prompt.trim().to_owned();
        if trimmed.is_empty() {
            return;
        }

        self.input.update(cx, |state, cx| {
            state.set_value("", window, cx);
        });

        let user_id = self.alloc_msg_id();
        self.messages.push(ChatMessage {
            id: user_id,
            role: MessageRole::User,
            content: trimmed.clone(),
            meta: None,
        });

        let assistant_id = self.alloc_msg_id();
        self.messages.push(ChatMessage {
            id: assistant_id,
            role: MessageRole::Assistant,
            content: String::new(),
            meta: Some("gerando...".to_owned()),
        });

        self.is_generating = true;
        self.is_stopping = false;
        self.rosa_accepted_turn = 0;
        self.normal_steps_turn = 0;
        self.status_text = "Inferencia em andamento...".to_owned();
        self.telemetry_active
            .store(!matches!(self.view_mode, ViewMode::Chat), Ordering::Relaxed);
        self.sync_probe_atomic();

        let _ = self.cmd_tx.send(EngineCommand::Send {
            prompt: trimmed,
            no_think: self.no_think,
            greedy: self.greedy,
        });
        self.chat_scroll.scroll_to_bottom();
        cx.notify();
    }

    pub(crate) fn sync_probe_atomic(&self) {
        let active = self.probe_control.is_enabled() && !matches!(self.view_mode, ViewMode::Chat);
        self.probe_control_atomic.store(
            self.probe_control.with_enabled(active).pack(),
            Ordering::Relaxed,
        );
    }

    pub(crate) fn set_probe_control(&mut self, next: ProbeControl, cx: &mut Context<Self>) {
        self.probe_control = next;
        self.sync_probe_atomic();
        cx.notify();
    }

    pub(crate) fn toggle_probe(&mut self, cx: &mut Context<Self>) {
        let next = self
            .probe_control
            .with_enabled(!self.probe_control.is_enabled());
        self.set_probe_control(next, cx);
    }

    pub(crate) fn set_probe_format(&mut self, format: FixedFormat, cx: &mut Context<Self>) {
        let next = self.probe_control.with_format(format);
        self.set_probe_control(next, cx);
    }

    pub(crate) fn step_probe_layer(&mut self, delta: isize, cx: &mut Context<Self>) {
        let n_layers = self.model_info.as_ref().map_or(24, |m| m.n_layers);
        if n_layers == 0 {
            return;
        }
        let cur = self.probe_control.layer_ix().min(n_layers - 1) as isize;
        let next_layer = (cur + delta).rem_euclid(n_layers as isize) as usize;
        let next = self
            .probe_control
            .with_target(next_layer, self.probe_control.head_ix());
        self.set_probe_control(next, cx);
    }

    pub(crate) fn step_probe_head(&mut self, delta: isize, cx: &mut Context<Self>) {
        let n_heads = self.model_info.as_ref().map_or(32, |m| m.n_heads);
        if n_heads == 0 {
            return;
        }
        let cur = self.probe_control.head_ix().min(n_heads - 1) as isize;
        let next_head = (cur + delta).rem_euclid(n_heads as isize) as usize;
        let next = self
            .probe_control
            .with_target(self.probe_control.layer_ix(), next_head);
        self.set_probe_control(next, cx);
    }

    pub(crate) fn resync_probe(&mut self, cx: &mut Context<Self>) {
        let next = self.probe_control.bump_reset_gen();
        self.set_probe_control(next, cx);
    }

    pub(crate) fn target_hottest_head(&mut self, cx: &mut Context<Self>) {
        let Some(snap) = self.latest_snapshot.as_ref() else {
            return;
        };
        if snap.n_heads == 0 || snap.head_deltas.is_empty() {
            return;
        }
        let mut best_ix = 0_usize;
        let mut best_val = f32::NEG_INFINITY;
        for (ix, &val) in snap.head_deltas.iter().enumerate() {
            if val > best_val {
                best_val = val;
                best_ix = ix;
            }
        }
        let layer_ix = best_ix / snap.n_heads;
        let head_ix = best_ix % snap.n_heads;
        let next = self.probe_control.with_target(layer_ix, head_ix);
        self.set_probe_control(next, cx);
    }

    pub fn stop_generation(&mut self, cx: &mut Context<Self>) {
        if !self.is_generating || self.is_stopping {
            return;
        }
        self.is_stopping = true;
        self.cancel_flag.store(true, Ordering::Relaxed);
        self.status_text = "Parando geracao...".to_owned();
        cx.notify();
    }

    pub fn reset_session(&mut self, cx: &mut Context<Self>) {
        if self.is_loading || self.is_generating {
            return;
        }
        self.messages.clear();
        self.token_trace.clear();
        self.tps_history.clear();
        self.latest_snapshot = None;
        self.rosa_accepted_turn = 0;
        self.normal_steps_turn = 0;
        self.last_ffn_sparsity = None;
        self.total_tokens_seen = 0;
        self.status_text = "Resetando estado O(1) + ROSA...".to_owned();
        let _ = self.cmd_tx.send(EngineCommand::Reset);
        cx.notify();
    }

    fn drain_engine_events(&mut self, cx: &mut Context<Self>) {
        let mut changed = false;
        while let Ok(evt) = self.evt_rx.try_recv() {
            changed = true;
            match evt {
                EngineEvent::Loaded {
                    model_path,
                    load_ms,
                    weight_bytes,
                    state_bytes,
                    n_layers,
                    n_heads,
                    d_model,
                } => {
                    self.is_loading = false;
                    self.status_text = format!(
                        "Pronto · {:.1} MiB carregado em {:.1} ms",
                        weight_bytes as f64 / (1024.0 * 1024.0),
                        load_ms,
                    );
                    self.model_info = Some(ModelInfo {
                        model_path,
                        load_ms,
                        weight_bytes,
                        state_bytes,
                        n_layers,
                        n_heads,
                        d_model,
                    });
                }
                EngineEvent::LoadError(msg) => {
                    self.is_loading = false;
                    self.status_text = msg.clone();
                    let id = self.alloc_msg_id();
                    self.messages.push(ChatMessage {
                        id,
                        role: MessageRole::System,
                        content: msg,
                        meta: None,
                    });
                }
                EngineEvent::TokenChunk(chunk) => {
                    if let Some(last) = self.messages.last_mut() {
                        if matches!(last.role, MessageRole::Assistant) {
                            last.content.push_str(&chunk);
                        }
                    }
                    self.chat_scroll.scroll_to_bottom();
                }
                EngineEvent::Telemetry(mut snap) => {
                    if snap.head_deltas.iter().all(|&d| d == 0.0) {
                        if let Some(prev) = &self.latest_snapshot {
                            if prev.head_deltas.len() == snap.head_deltas.len() {
                                snap.head_deltas.clone_from(&prev.head_deltas);
                            }
                        }
                    }
                    match snap.origin {
                        TokenOrigin::Normal => {
                            self.normal_steps_turn = self.normal_steps_turn.saturating_add(1);
                        }
                        TokenOrigin::RosaSpeculative => {
                            self.rosa_accepted_turn = self.rosa_accepted_turn.saturating_add(1);
                        }
                    }
                    self.total_tokens_seen = snap.total_tokens_seen;

                    let tok_id = self.next_tok_id;
                    self.next_tok_id = self.next_tok_id.saturating_add(1);
                    if self.token_trace.len() >= MAX_TRACE_TOKENS {
                        self.token_trace.pop_front();
                    }
                    self.token_trace.push_back(TokenTraceItem {
                        id: tok_id,
                        text: snap.token_text.clone(),
                        origin: snap.origin,
                    });

                    if snap.instant_tps > 0.0 {
                        if self.tps_history.len() >= MAX_TPS_SAMPLES {
                            self.tps_history.pop_front();
                        }
                        self.tps_history.push_back(TpsSample {
                            tps: snap.instant_tps,
                            origin: snap.origin,
                        });
                    }

                    if !self.is_stopping {
                        self.status_text = format!(
                            "Gerando · {:.1} tok/s · ROSA {} / Normal {}",
                            snap.instant_tps, self.rosa_accepted_turn, self.normal_steps_turn,
                        );
                    }
                    self.latest_snapshot = Some(snap);
                }
                EngineEvent::TurnDone {
                    prompt_tokens,
                    generated_tokens,
                    elapsed_ms,
                    total_tokens_seen,
                    state_bytes,
                    ffn_sparsity,
                    stopped_by_user,
                } => {
                    self.is_generating = false;
                    self.is_stopping = false;
                    self.total_tokens_seen = total_tokens_seen;
                    self.last_ffn_sparsity = ffn_sparsity;
                    let tps = if elapsed_ms > 0.0 {
                        generated_tokens as f64 / (elapsed_ms / 1_000.0)
                    } else {
                        0.0
                    };
                    let skip_str = ffn_sparsity
                        .map(|r| format!(" · FFN skip {:.1}%", r * 100.0))
                        .unwrap_or_default();
                    let stop_str = if stopped_by_user {
                        " · interrompido"
                    } else {
                        ""
                    };
                    let meta = format!(
                        "prompt {prompt_tokens} tok · gen {generated_tokens} tok · {tps:.1} tok/s ({elapsed_ms:.0} ms){skip_str}{stop_str}"
                    );
                    if let Some(last) = self.messages.last_mut() {
                        if matches!(last.role, MessageRole::Assistant) {
                            last.meta = Some(meta.clone());
                        }
                    }
                    self.status_text = format!(
                        "{} · {tps:.1} tok/s · estado O(1): {:.1} KiB",
                        if stopped_by_user {
                            "Interrompido"
                        } else {
                            "Pronto"
                        },
                        state_bytes as f64 / 1024.0
                    );
                }
                EngineEvent::ResetDone { state_bytes } => {
                    self.status_text = format!(
                        "Sessao limpa · estado O(1): {:.1} KiB",
                        state_bytes as f64 / 1024.0
                    );
                }
                EngineEvent::Error(err) => {
                    self.is_generating = false;
                    self.is_stopping = false;
                    self.status_text = format!("Erro: {err}");
                    let id = self.alloc_msg_id();
                    self.messages.push(ChatMessage {
                        id,
                        role: MessageRole::System,
                        content: err,
                        meta: None,
                    });
                }
            }
        }
        if changed {
            cx.notify();
        }
    }

    fn render_toolbar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let mode_btn = |id: &'static str, label: &'static str, target: ViewMode| {
            let active = self.view_mode == target;
            let btn = Button::new(id).small().label(label);
            let btn = if active { btn.primary() } else { btn.ghost() };
            btn.on_click(cx.listener(move |this, _, _, cx| {
                this.set_view_mode(target, cx);
            }))
        };

        h_flex()
            .w_full()
            .px_4()
            .py_2()
            .gap_3()
            .justify_between()
            .border_b_1()
            .border_color(cx.theme().border)
            .bg(cx.theme().secondary)
            .child(
                h_flex()
                    .gap_3()
                    .child(
                        div()
                            .font_semibold()
                            .text_sm()
                            .child("NS Studio · RWKV-7 + ROSA"),
                    )
                    .child(
                        h_flex()
                            .gap_1()
                            .child(mode_btn("mode-chat", "Chat", ViewMode::Chat))
                            .child(mode_btn("mode-split", "Dividido", ViewMode::Split))
                            .child(mode_btn("mode-xray", "Raio-X", ViewMode::XRay)),
                    ),
            )
            .child(
                h_flex()
                    .gap_3()
                    .child(
                        Switch::new("sw-nothink")
                            .label("No-Think")
                            .checked(self.no_think)
                            .on_change(cx.listener(|this, next, _, cx| {
                                this.no_think = *next;
                                cx.notify();
                            })),
                    )
                    .child(
                        Switch::new("sw-greedy")
                            .label("Greedy")
                            .checked(self.greedy)
                            .on_change(cx.listener(|this, next, _, cx| {
                                this.greedy = *next;
                                cx.notify();
                            })),
                    )
                    .child(
                        Switch::new("sw-theme")
                            .label("Escuro")
                            .checked(self.dark_mode)
                            .on_change(cx.listener(|this, next, _, cx| {
                                this.dark_mode = *next;
                                let mode = if *next {
                                    ThemeMode::Dark
                                } else {
                                    ThemeMode::Light
                                };
                                Theme::change(mode, None, cx);
                                cx.notify();
                            })),
                    )
                    .child(
                        Button::new("btn-reset")
                            .small()
                            .outline()
                            .label("Limpar")
                            .disabled(self.is_loading || self.is_generating)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.reset_session(cx);
                            })),
                    ),
            )
    }

    fn render_status_bar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let model_label = self
            .model_info
            .as_ref()
            .map(|m| {
                format!(
                    "{} · {}L × {}H (d={}) · estado O(1): {:.1} KiB",
                    m.model_path,
                    m.n_layers,
                    m.n_heads,
                    m.d_model,
                    m.state_bytes as f64 / 1024.0
                )
            })
            .unwrap_or_else(|| "Inicializando motor ns-llm...".to_owned());

        let ctx_label = format!("ctx: {} tok", self.total_tokens_seen);

        h_flex()
            .w_full()
            .px_4()
            .py_1()
            .justify_between()
            .border_t_1()
            .border_color(cx.theme().border)
            .bg(cx.theme().secondary)
            .text_xs()
            .text_color(cx.theme().muted_foreground)
            .child(self.status_text.clone())
            .child(h_flex().gap_4().child(ctx_label).child(model_label))
    }
}

impl Render for StudioView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let body = match self.view_mode {
            ViewMode::Chat => h_flex()
                .items_stretch()
                .flex_1()
                .min_h_0()
                .w_full()
                .overflow_hidden()
                .child(self.render_chat_pane(window, cx)),
            ViewMode::XRay => h_flex()
                .items_stretch()
                .flex_1()
                .min_h_0()
                .w_full()
                .overflow_hidden()
                .child(self.render_xray_pane(cx)),
            ViewMode::Split => h_flex()
                .items_stretch()
                .flex_1()
                .min_h_0()
                .w_full()
                .overflow_hidden()
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .w_1_2()
                        .h_full()
                        .min_w_0()
                        .min_h_0()
                        .overflow_hidden()
                        .border_r_1()
                        .border_color(cx.theme().border)
                        .child(self.render_chat_pane(window, cx)),
                )
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .w_1_2()
                        .h_full()
                        .min_w_0()
                        .min_h_0()
                        .overflow_hidden()
                        .child(self.render_xray_pane(cx)),
                ),
        };

        v_flex()
            .size_full()
            .overflow_hidden()
            .bg(cx.theme().background)
            .text_color(cx.theme().foreground)
            .child(self.render_toolbar(cx))
            .child(body)
            .child(self.render_status_bar(cx))
    }
}
