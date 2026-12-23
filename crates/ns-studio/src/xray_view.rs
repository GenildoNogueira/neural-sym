use gpui_kit::component::{
    ActiveTheme as _, Sizable as _, StyledExt as _,
    button::{Button, ButtonVariants as _},
    h_flex,
    scroll::ScrollableElement as _,
    v_flex,
};
use gpui_kit::*;
use ns_llm::telemetry::{LiveStepSnapshot, TokenOrigin};
use ns_llm::wkv_probe::FixedFormat;

use crate::state::{HeatmapMetric, StudioView};

fn heat_color(norm: f32, muted: Hsla, primary: Hsla, accent: Hsla, destructive: Hsla) -> Hsla {
    let t = norm.clamp(0.0, 1.0);
    if t < 0.04 {
        muted
    } else if t < 0.55 {
        let u = (t - 0.04) / 0.51;
        Hsla {
            h: primary.h,
            s: primary.s,
            l: muted.l + (primary.l - muted.l) * u,
            a: 0.30 + 0.70 * u,
        }
    } else {
        let u = (t - 0.55) / 0.45;
        Hsla {
            h: accent.h + (destructive.h - accent.h) * u,
            s: primary.s.max(destructive.s),
            l: primary.l + (destructive.l - primary.l) * u,
            a: 1.0,
        }
    }
}

fn sanitize_token_label(text: &str) -> String {
    text.replace('\n', "↵").replace('\t', "→")
}

impl StudioView {

    fn render_hw_probe_panel(
        &self,
        snap: Option<&LiveStepSnapshot>,
        n_layers: usize,
        n_heads: usize,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let theme = cx.theme();
        let border_col = theme.border;
        let muted_bg = theme.muted;
        let secondary_bg = theme.secondary;
        let fg_muted = theme.muted_foreground;
        let primary = theme.primary;
        let accent = theme.accent;
        let destructive = theme.danger;
        let radius = theme.radius;

        let ctrl = self.probe_control;
        let enabled = ctrl.is_enabled();
        let target_layer = ctrl.layer_ix().min(n_layers.saturating_sub(1));
        let target_head = ctrl.head_ix().min(n_heads.saturating_sub(1));
        let probe = snap.and_then(|s| s.hw_probe.as_ref());

        let toggle_btn = {
            let b = Button::new("probe-toggle")
                .xsmall()
                .label(if enabled { "Sonda: ON" } else { "Sonda: OFF" });
            let b = if enabled { b.primary() } else { b.ghost() };
            b.on_click(cx.listener(|this, _, _, cx| this.toggle_probe(cx)))
        };

        let fmt_buttons = FixedFormat::ALL.into_iter().map(|fmt| {
            let active = ctrl.format() == fmt;
            let b = Button::new(fmt.button_id()).xsmall().label(fmt.label());
            let b = if active { b.primary() } else { b.ghost() };
            b.on_click(cx.listener(move |this, _, _, cx| this.set_probe_format(fmt, cx)))
        });

        let layer_dec = Button::new("probe-layer-dec")
            .xsmall()
            .ghost()
            .label("−")
            .on_click(cx.listener(|this, _, _, cx| this.step_probe_layer(-1, cx)));
        let layer_inc = Button::new("probe-layer-inc")
            .xsmall()
            .ghost()
            .label("+")
            .on_click(cx.listener(|this, _, _, cx| this.step_probe_layer(1, cx)));

        let head_dec = Button::new("probe-head-dec")
            .xsmall()
            .ghost()
            .label("−")
            .on_click(cx.listener(|this, _, _, cx| this.step_probe_head(-1, cx)));
        let head_inc = Button::new("probe-head-inc")
            .xsmall()
            .ghost()
            .label("+")
            .on_click(cx.listener(|this, _, _, cx| this.step_probe_head(1, cx)));

        let hot_btn = Button::new("probe-hot")
            .xsmall()
            .ghost()
            .label("Pico |ΔS|")
            .on_click(cx.listener(|this, _, _, cx| this.target_hottest_head(cx)));
        let resync_btn = Button::new("probe-resync")
            .xsmall()
            .ghost()
            .label("Re-sync S")
            .on_click(cx.listener(|this, _, _, cx| this.resync_probe(cx)));

        let controls_row = h_flex()
            .w_full()
            .flex_wrap()
            .justify_between()
            .gap_2()
            .child(
                h_flex()
                    .gap_1()
                    .child(toggle_btn)
                    .children(fmt_buttons),
            )
            .child(
                h_flex()
                    .gap_1()
                    .child(layer_dec)
                    .child(
                        div()
                            .px_1()
                            .text_xs()
                            .font_semibold()
                            .child(format!("L{target_layer:02}")),
                    )
                    .child(layer_inc)
                    .child(head_dec)
                    .child(
                        div()
                            .px_1()
                            .text_xs()
                            .font_semibold()
                            .child(format!("H{target_head:02}")),
                    )
                    .child(head_inc)
                    .child(hot_btn)
                    .child(resync_btn),
            );

        let body = if let Some(p) = probe {
            let max_stage = p
                .decay_rms()
                .max(p.delta_rms())
                .max(p.write_rms())
                .max(p.read_rms())
                .max(1e-4_f32);

            let stage_box = |id: &'static str, title: &'static str, eq: &'static str, rms: f32, col: Hsla| {
                let frac = (rms / max_stage).clamp(0.04, 1.0);
                v_flex()
                    .id(id)
                    .flex_1()
                    .min_w_0()
                    .p_2()
                    .gap_1()
                    .rounded(radius)
                    .border_1()
                    .border_color(border_col)
                    .bg(muted_bg)
                    .child(div().text_xs().font_semibold().child(title))
                    .child(div().text_xs().text_color(fg_muted).child(eq))
                    .child(
                        div()
                            .w_full()
                            .h_2()
                            .rounded(radius)
                            .bg(secondary_bg)
                            .overflow_hidden()
                            .child(div().h_full().w(relative(frac)).bg(col)),
                    )
                    .child(div().text_xs().text_color(fg_muted).child(format!("RMS {rms:.4}")))
            };

            let pipeline_row = h_flex()
                .w_full()
                .gap_2()
                .child(stage_box(
                    "probe-stage-decay",
                    "1. Decaimento",
                    "S · w_t",
                    p.decay_rms(),
                    primary,
                ))
                .child(stage_box(
                    "probe-stage-delta",
                    "2. Regra Delta",
                    "-sa · a⊙κ̂",
                    p.delta_rms(),
                    destructive,
                ))
                .child(stage_box(
                    "probe-stage-write",
                    "3. Escrita",
                    "+ v_t · k̃_t",
                    p.write_rms(),
                    accent,
                ))
                .child(stage_box(
                    "probe-stage-read",
                    "4. Leitura",
                    "y = S' · r_t",
                    p.read_rms(),
                    primary,
                ));

            let sram_bytes = p
                .head_dim()
                .saturating_mul(p.head_dim())
                .saturating_mul(usize::from(p.format().bit_width()) / 8);
            let sat_color = if p.saturations() > 0 {
                destructive
            } else {
                fg_muted
            };

            let stat_box = |id: &'static str, title: &'static str, val: String, sub: String, highlight: Option<Hsla>| {
                let mut val_el = div().text_sm().font_semibold();
                if let Some(c) = highlight {
                    val_el = val_el.text_color(c);
                }
                v_flex()
                    .id(id)
                    .flex_1()
                    .min_w_0()
                    .p_2()
                    .gap_1()
                    .rounded(radius)
                    .border_1()
                    .border_color(border_col)
                    .bg(muted_bg)
                    .child(div().text_xs().text_color(fg_muted).child(title))
                    .child(val_el.child(val))
                    .child(div().text_xs().text_color(fg_muted).child(sub))
            };

            let stats_row = h_flex()
                .w_full()
                .gap_2()
                .child(stat_box(
                    "probe-card-y",
                    "Erro Saida y (f32 vs HW)",
                    format!("MAE {:.5}", p.y_mae()),
                    format!("max {:.5}", p.y_max_abs_err()),
                    None,
                ))
                .child(stat_box(
                    "probe-card-s",
                    "Deriva Matriz S",
                    format!("L2 {:.4}", p.s_drift_l2()),
                    format!("max |ΔS| {:.5}", p.s_max_abs_err()),
                    None,
                ))
                .child(stat_box(
                    "probe-card-sat",
                    "Saturacoes Registrador",
                    format!("{} clips", p.saturations()),
                    format!("{} ({} bits)", p.format().label(), p.format().bit_width()),
                    (p.saturations() > 0).then_some(sat_color),
                ))
                .child(stat_box(
                    "probe-card-hw",
                    "Custo Silicio / Token",
                    format!("{} mul", p.mult_ops()),
                    format!("{} add · {} KiB SRAM", p.add_ops(), sram_bytes / 1024),
                    None,
                ));

            let hd = p.head_dim();
            let diff_vals = p.diff_map().to_vec();
            let diff_max = p.s_max_abs_err().max(1e-5_f32);
            let diff_canvas = canvas(
                |_, _, _| (),
                move |bounds, (), window, _| {
                    if hd == 0 || diff_vals.len() != hd * hd {
                        return;
                    }
                    let total_w = f32::from(bounds.size.width);
                    let total_h = f32::from(bounds.size.height);
                    if total_w <= 1.0 || total_h <= 1.0 {
                        return;
                    }
                    let cw = total_w / hd as f32;
                    let ch = total_h / hd as f32;
                    for row in 0..hd {
                        for col in 0..hd {
                            let v = diff_vals[row * hd + col];
                            let color = heat_color(
                                v / diff_max,
                                muted_bg,
                                primary,
                                accent,
                                destructive,
                            );
                            window.paint_quad(fill(
                                Bounds {
                                    origin: point(
                                        bounds.origin.x + px(col as f32 * cw),
                                        bounds.origin.y + px(row as f32 * ch),
                                    ),
                                    size: size(px(cw.max(1.0)), px(ch.max(1.0))),
                                },
                                color,
                            ));
                        }
                    }
                },
            )
            .w_full()
            .h(px(160.0));

            v_flex()
                .w_full()
                .gap_2()
                .child(pipeline_row)
                .child(stats_row)
                .child(diff_canvas)
                .child(
                    h_flex()
                        .w_full()
                        .justify_between()
                        .text_xs()
                        .text_color(fg_muted)
                        .child(format!(
                            "Mapa |S_f32 - S_hw| ({hd}×{hd}) · L{:02} H{:02} · backend {}",
                            p.layer_ix(),
                            p.head_ix(),
                            p.backend_name()
                        ))
                        .child(format!("escala max={diff_max:.5}")),
                )
                .into_any_element()
        } else {
            div()
                .text_xs()
                .text_color(fg_muted)
                .child(if enabled {
                    "Envie uma mensagem para observar a celula WKV-7 em ponto fixo passo a passo."
                } else {
                    "Sonda em ponto fixo pausada (zero custo no decode). Clique em Sonda: OFF para ativar."
                })
                .into_any_element()
        };

        v_flex()
            .id("probe-panel")
            .w_full()
            .p_3()
            .gap_2()
            .rounded(radius)
            .border_1()
            .border_color(border_col)
            .bg(secondary_bg)
            .child(
                h_flex()
                    .w_full()
                    .justify_between()
                    .child(
                        div()
                            .text_xs()
                            .font_semibold()
                            .text_color(fg_muted)
                            .child("Placa Logica WKV-7 · Sonda em Ponto Fixo (f32 vs. Hardware)"),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(fg_muted)
                            .child("1 cabeca espelhada ao vivo"),
                    ),
            )
            .child(controls_row)
            .child(body)
    }

    pub(crate) fn render_xray_pane(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let border_col = theme.border;
        let muted_bg = theme.muted;
        let secondary_bg = theme.secondary;
        let fg_muted = theme.muted_foreground;
        let primary = theme.primary;
        let accent = theme.accent;
        let destructive = theme.danger;
        let radius = theme.radius;

        let snap = self.latest_snapshot.as_ref();
        let instant_tps = snap.map_or(0.0, |s| s.instant_tps);
        let state_kib = snap
            .map(|s| s.state_bytes as f64 / 1024.0)
            .or_else(|| {
                self.model_info
                    .as_ref()
                    .map(|m| m.state_bytes as f64 / 1024.0)
            })
            .unwrap_or(0.0);
        let rosa_tokens = snap.map_or(0, |s| s.rosa_tokens);
        let rosa_states = snap.map_or(0, |s| s.rosa_states);
        let total_turn = self.rosa_accepted_turn + self.normal_steps_turn;
        let rosa_pct = if total_turn > 0 {
            (self.rosa_accepted_turn as f64 / total_turn as f64) * 100.0
        } else {
            0.0
        };
        let ffn_skip = self
            .last_ffn_sparsity
            .map(|r| format!("{:.1}%", r * 100.0))
            .unwrap_or_else(|| "—".to_owned());

        let metric_card = |id: &'static str, title: &'static str, value: String, sub: String| {
            v_flex()
                .id(id)
                .flex_1()
                .min_w_0()
                .p_3()
                .gap_1()
                .rounded(radius)
                .border_1()
                .border_color(border_col)
                .bg(secondary_bg)
                .child(div().text_xs().text_color(fg_muted).child(title))
                .child(div().text_base().font_semibold().child(value))
                .child(div().text_xs().text_color(fg_muted).child(sub))
        };

        let n_layers = snap
            .map(|s| s.n_layers)
            .or_else(|| self.model_info.as_ref().map(|m| m.n_layers))
            .unwrap_or(24);
        let n_heads = snap
            .map(|s| s.n_heads)
            .or_else(|| self.model_info.as_ref().map(|m| m.n_heads))
            .unwrap_or(32);
        let values: Vec<f32> = match snap {
            Some(s) => match self.heatmap_metric {
                HeatmapMetric::Delta => s.head_deltas.clone(),
                HeatmapMetric::Energy => s.head_energies.clone(),
            },
            None => vec![0.0; n_layers * n_heads],
        };
        let max_val = values.iter().copied().fold(0.0_f32, f32::max).max(1e-6_f32);

        let heatmap_canvas = canvas(
            |_, _, _| (),
            move |bounds, (), window, _| {
                if n_layers == 0 || n_heads == 0 {
                    return;
                }
                let total_w = f32::from(bounds.size.width);
                let total_h = f32::from(bounds.size.height);
                if total_w <= 1.0 || total_h <= 1.0 {
                    return;
                }
                let cell_w = total_w / n_heads as f32;
                let cell_h = total_h / n_layers as f32;
                let gap = 1.0_f32;

                for layer in 0..n_layers {
                    for head in 0..n_heads {
                        let idx = layer * n_heads + head;
                        let v = values.get(idx).copied().unwrap_or(0.0);
                        let color = heat_color(v / max_val, muted_bg, primary, accent, destructive);
                        let x = bounds.origin.x + px(head as f32 * cell_w);
                        let y = bounds.origin.y + px(layer as f32 * cell_h);
                        let w = px((cell_w - gap).max(1.0));
                        let h = px((cell_h - gap).max(1.0));
                        window.paint_quad(fill(
                            Bounds {
                                origin: point(x, y),
                                size: size(w, h),
                            },
                            color,
                        ));
                    }
                }
            },
        )
        .w_full()
        .h(px(216.0));

        let tps_samples: Vec<(f64, TokenOrigin)> =
            self.tps_history.iter().map(|s| (s.tps, s.origin)).collect();
        let max_tps = tps_samples.iter().map(|&(t, _)| t).fold(40.0_f64, f64::max);

        let sparkline_canvas = canvas(
            |_, _, _| (),
            move |bounds, (), window, _| {
                let total_w = f32::from(bounds.size.width);
                let total_h = f32::from(bounds.size.height);
                if tps_samples.is_empty() || total_w <= 1.0 || total_h <= 1.0 {
                    return;
                }
                let slots = 64_usize;
                let bar_w = total_w / slots as f32;
                let start_slot = slots.saturating_sub(tps_samples.len());
                for (i, &(tps, origin)) in tps_samples.iter().enumerate() {
                    let frac = (tps / max_tps).clamp(0.05, 1.0) as f32;
                    let bh = (total_h * frac).max(2.0);
                    let x = bounds.origin.x + px((start_slot + i) as f32 * bar_w);
                    let y = bounds.origin.y + px(total_h - bh);
                    let col = match origin {
                        TokenOrigin::Normal => primary,
                        TokenOrigin::RosaSpeculative => destructive,
                    };
                    window.paint_quad(fill(
                        Bounds {
                            origin: point(x, y),
                            size: size(px((bar_w - 1.5).max(1.5)), px(bh)),
                        },
                        col,
                    ));
                }
            },
        )
        .w_full()
        .h(px(72.0));

        let top_tokens_panel = v_flex()
            .w_full()
            .p_3()
            .gap_2()
            .rounded(radius)
            .border_1()
            .border_color(border_col)
            .bg(secondary_bg)
            .child(
                div()
                    .text_xs()
                    .font_semibold()
                    .text_color(fg_muted)
                    .child("Top-5 Candidatos (Softmax em tempo real)"),
            )
            .child(match snap {
                Some(s) if !s.top_tokens.is_empty() => v_flex()
                    .w_full()
                    .gap_1()
                    .children(s.top_tokens.iter().map(|cand| {
                        let pct = (cand.prob * 100.0).clamp(0.0, 100.0);
                        let label = sanitize_token_label(&cand.text);
                        h_flex()
                            .id(("top-cand", cand.token_id))
                            .w_full()
                            .gap_2()
                            .text_xs()
                            .child(div().w_24().overflow_hidden().child(format!("\"{label}\"")))
                            .child(
                                div()
                                    .flex_1()
                                    .h_2()
                                    .rounded(radius)
                                    .bg(muted_bg)
                                    .overflow_hidden()
                                    .child(
                                        div()
                                            .h_full()
                                            .w(relative(cand.prob.clamp(0.0, 1.0)))
                                            .bg(primary),
                                    ),
                            )
                            .child(
                                div()
                                    .w_24()
                                    .text_color(fg_muted)
                                    .child(format!("{pct:5.1}% ({:.1})", cand.logit)),
                            )
                    }))
                    .into_any_element(),
                _ => div()
                    .text_xs()
                    .text_color(fg_muted)
                    .child(
                        "Envie uma mensagem no modo Dividido ou Raio-X para inspecionar os logits.",
                    )
                    .into_any_element(),
            });

        let trace_panel =
            v_flex()
                .w_full()
                .p_3()
                .gap_2()
                .rounded(radius)
                .border_1()
                .border_color(border_col)
                .bg(secondary_bg)
                .child(
                    h_flex()
                        .w_full()
                        .justify_between()
                        .child(
                            div()
                                .text_xs()
                                .font_semibold()
                                .text_color(fg_muted)
                                .child("Fita de Tokens (origem: Normal vs. ROSA chunk4)"),
                        )
                        .child(
                            div()
                                .text_xs()
                                .text_color(fg_muted)
                                .child(format!("ultimos {} tokens", self.token_trace.len())),
                        ),
                )
                .child(h_flex().w_full().flex_wrap().gap_1().children(
                    self.token_trace.iter().map(|item| {
                        let bg = match item.origin {
                            TokenOrigin::Normal => muted_bg,
                            TokenOrigin::RosaSpeculative => destructive,
                        };
                        div()
                            .id(("trace-tok", item.id))
                            .px_1()
                            .rounded(radius)
                            .bg(bg)
                            .text_xs()
                            .child(sanitize_token_label(&item.text))
                    }),
                ));

        let delta_btn = {
            let active = self.heatmap_metric == HeatmapMetric::Delta;
            let b = Button::new("hm-delta").xsmall().label("Atividade |ΔS|");
            let b = if active { b.primary() } else { b.ghost() };
            b.on_click(cx.listener(|this, _, _, cx| {
                this.heatmap_metric = HeatmapMetric::Delta;
                cx.notify();
            }))
        };
        let energy_btn = {
            let active = self.heatmap_metric == HeatmapMetric::Energy;
            let b = Button::new("hm-energy").xsmall().label("Energia |S|");
            let b = if active { b.primary() } else { b.ghost() };
            b.on_click(cx.listener(|this, _, _, cx| {
                this.heatmap_metric = HeatmapMetric::Energy;
                cx.notify();
            }))
        };

        div()
            .id("xray-scroll-region")
            .flex_1()
            .min_w_0()
            .min_h_0()
            .size_full()
            .overflow_y_scrollbar()
            .child(
                v_flex()
                    .w_full()
                    .p_4()
                    .gap_3()
                    .child(
                        h_flex()
                            .w_full()
                            .gap_2()
                            .child(metric_card(
                                "card-tps",
                                "Velocidade Instantanea",
                                format!("{instant_tps:.1} tok/s"),
                                format!("pico grafico: {max_tps:.0} tok/s"),
                            ))
                            .child(metric_card(
                                "card-state",
                                "Estado WKV-7 O(1)",
                                format!("{state_kib:.1} KiB"),
                                format!("fixo · ctx {} tok", self.total_tokens_seen),
                            ))
                            .child(metric_card(
                                "card-rosa",
                                "ROSA Automaton",
                                format!("{rosa_pct:.0}% spec"),
                                format!("{rosa_tokens} tok · {rosa_states} estados"),
                            ))
                            .child(metric_card(
                                "card-ffn",
                                "Esparsidade ReLU²",
                                ffn_skip,
                                "colunas puladas em W_val".to_owned(),
                            )),
                    )
                    .child(
                        v_flex()
                            .w_full()
                            .p_3()
                            .gap_2()
                            .rounded(radius)
                            .border_1()
                            .border_color(border_col)
                            .bg(secondary_bg)
                            .child(
                                h_flex()
                                    .w_full()
                                    .justify_between()
                                    .child(
                                        div()
                                            .text_xs()
                                            .font_semibold()
                                            .text_color(fg_muted)
                                            .child(format!(
                                                "Estado Matricial WKV-7 ({n_layers} camadas × {n_heads} cabecas = {} matrizes 64×64)",
                                                n_layers * n_heads
                                            )),
                                    )
                                    .child(h_flex().gap_1().child(delta_btn).child(energy_btn)),
                            )
                            .child(heatmap_canvas)
                            .child(
                                h_flex()
                                    .w_full()
                                    .justify_between()
                                    .text_xs()
                                    .text_color(fg_muted)
                                    .child("Linhas: Camada 0 (topo) → Camada 23 (base)")
                                    .child(format!(
                                        "Colunas: Cabeca 0 → {} · max={max_val:.3}",
                                        n_heads.saturating_sub(1)
                                    )),
                            ),
                    )
                    .child(self.render_hw_probe_panel(snap, n_layers, n_heads, cx))
                    .child(
                        v_flex()
                            .w_full()
                            .p_3()
                            .gap_2()
                            .rounded(radius)
                            .border_1()
                            .border_color(border_col)
                            .bg(secondary_bg)
                            .child(
                                h_flex()
                                    .w_full()
                                    .justify_between()
                                    .child(
                                        div()
                                            .text_xs()
                                            .font_semibold()
                                            .text_color(fg_muted)
                                            .child("Throughput por Token (ultimos 64 passos)"),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(fg_muted)
                                            .child("Primaria = 1-a-1 · Destaque = ROSA chunk4"),
                                    ),
                            )
                            .child(sparkline_canvas),
                    )
                    .child(top_tokens_panel)
                    .child(trace_panel),
            )
    }
}
