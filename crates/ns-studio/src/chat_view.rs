use gpui_kit::component::{
    ActiveTheme as _, Disableable as _, StyledExt as _,
    button::{Button, ButtonVariants as _},
    h_flex,
    input::Input,
    scroll::ScrollableElement as _,
    text::TextView,
    v_flex,
};
use gpui_kit::*;

use crate::state::{ChatMessage, MessageRole, StudioView, ViewMode};

/// Separa o bloco `<think>...</think>` da resposta final em Markdown.
fn split_think_and_answer(content: &str, is_streaming_last: bool, no_think: bool) -> (Option<String>, String) {
    if let Some(end_idx) = content.find("</think>") {
        let raw_thought = content[..end_idx].trim_start();
        let thought = raw_thought
            .strip_prefix("<think>")
            .or_else(|| raw_thought.strip_prefix('>'))
            .unwrap_or(raw_thought)
            .trim()
            .to_owned();
        let answer = content[end_idx + "</think>".len()..].trim_start().to_owned();
        let thought_opt = if thought.is_empty() { None } else { Some(thought) };
        return (thought_opt, answer);
    }

    let trimmed = content.trim_start();
    if let Some(rest) = trimmed.strip_prefix("<think>") {
        return (Some(rest.trim().to_owned()), String::new());
    }

    // No RWKV-7 G1 com No-Think desligado, o prompt termina em `<think` e o primeiro token é `>`.
    if is_streaming_last && !no_think {
        if let Some(rest) = trimmed.strip_prefix('>') {
            return (Some(rest.trim().to_owned()), String::new());
        }
    }

    (None, content.to_owned())
}

impl StudioView {
    pub(crate) fn render_chat_pane(&self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let bg_user = theme.secondary;
        let bg_assistant = theme.muted;
        let bg_thought = theme.background;
        let border_col = theme.border;
        let accent_col = theme.primary;
        let fg_muted = theme.muted_foreground;
        let radius = theme.radius;
        let danger = theme.danger;
        let is_solo_chat = matches!(self.view_mode, ViewMode::Chat);
        let last_msg_id = self.messages.last().map(|m| m.id);

        let messages_inner = if self.messages.is_empty() {
            v_flex()
                .flex_1()
                .items_center()
                .justify_center()
                .gap_2()
                .p_6()
                .child(
                    div()
                        .text_base()
                        .font_semibold()
                        .child("RWKV-7 1.5B + ROSA"),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(fg_muted)
                        .child("Converse normalmente abaixo. Alternar para 'Dividido' ou 'Raio-X' no topo abre a telemetria neural ao vivo, mesmo durante a resposta."),
                )
                .into_any_element()
        } else {
            v_flex()
                .w_full()
                .gap_3()
                .p_4()
                .children(self.messages.iter().map(|msg: &ChatMessage| {
                    let (role_label, bubble_bg, align_end) = match msg.role {
                        MessageRole::User => ("Voce", bg_user, true),
                        MessageRole::Assistant => ("RWKV-7", bg_assistant, false),
                        MessageRole::System => ("Sistema", danger, false),
                    };

                    let is_streaming_last = self.is_generating && last_msg_id == Some(msg.id);

                    let body_element = if msg.content.is_empty() {
                        div().text_sm().child("…").into_any_element()
                    } else if matches!(msg.role, MessageRole::Assistant) {
                        let (thought_opt, answer) =
                            split_think_and_answer(&msg.content, is_streaming_last, self.no_think);

                        let mut stack = v_flex().w_full().min_w_0().gap_2();

                        if let Some(thought) = thought_opt {
                            let thought_title = if answer.is_empty() && is_streaming_last {
                                "Pensando..."
                            } else {
                                "Pensamento"
                            };
                            stack = stack.child(
                                v_flex()
                                    .w_full()
                                    .min_w_0()
                                    .gap_1()
                                    .px_3()
                                    .py_2()
                                    .rounded(radius)
                                    .bg(bg_thought)
                                    .border_1()
                                    .border_color(border_col)
                                    .border_l_2()
                                    .border_color(accent_col)
                                    .child(
                                        div()
                                            .text_xs()
                                            .font_semibold()
                                            .text_color(fg_muted)
                                            .child(thought_title),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(fg_muted)
                                            .child(thought),
                                    ),
                            );
                        }

                        if !answer.is_empty() {
                            stack = stack.child(
                                div()
                                    .w_full()
                                    .min_w_0()
                                    .text_sm()
                                    .child(TextView::markdown(("msg-md", msg.id), answer.clone()).selectable(true)),
                            );
                        }

                        stack.into_any_element()
                    } else {
                        div()
                            .text_sm()
                            .child(msg.content.clone())
                            .into_any_element()
                    };

                    let mut card = v_flex()
                        .id(("chat-msg", msg.id))
                        .gap_1()
                        .p_3()
                        .rounded(radius)
                        .border_1()
                        .border_color(border_col)
                        .bg(bubble_bg)
                        .min_w_0();

                    card = if matches!(msg.role, MessageRole::Assistant) {
                        card.w_full()
                    } else {
                        card.max_w(relative(0.85))
                    };

                    card = card
                        .child(
                            div()
                                .text_xs()
                                .font_semibold()
                                .text_color(fg_muted)
                                .child(role_label),
                        )
                        .child(body_element);

                    if let Some(meta) = &msg.meta {
                        card = card.child(
                            div()
                                .text_xs()
                                .text_color(fg_muted)
                                .child(meta.clone()),
                        );
                    }

                    let row = h_flex().w_full();
                    if align_end {
                        row.justify_end().child(card)
                    } else {
                        row.justify_start().child(card)
                    }
                }))
                .into_any_element()
        };

        let messages_content = if is_solo_chat {
            h_flex()
                .w_full()
                .justify_center()
                .child(div().w_full().max_w(px(880.0)).min_w_0().child(messages_inner))
                .into_any_element()
        } else {
            messages_inner
        };

        let action_button = if self.is_generating {
            Button::new("btn-stop")
                .danger()
                .label(if self.is_stopping { "Parando..." } else { "Parar" })
                .disabled(self.is_stopping)
                .on_click(cx.listener(|this, _, _, cx| {
                    this.stop_generation(cx);
                }))
        } else {
            Button::new("btn-send")
                .primary()
                .label("Enviar")
                .disabled(self.is_loading)
                .on_click(cx.listener(|this, _, window, cx| {
                    this.submit_prompt(window, cx);
                }))
        };

        let composer_row = h_flex()
            .w_full()
            .gap_2()
            .child(div().flex_1().min_w_0().child(Input::new(&self.input)))
            .child(action_button);

        let composer_container = if is_solo_chat {
            h_flex()
                .w_full()
                .justify_center()
                .p_3()
                .border_t_1()
                .border_color(cx.theme().border)
                .child(div().w_full().max_w(px(880.0)).min_w_0().child(composer_row))
        } else {
            composer_row
                .p_3()
                .border_t_1()
                .border_color(cx.theme().border)
        };

        v_flex()
            .flex_1()
            .min_w_0()
            .min_h_0()
            .size_full()
            .child(
                div()
                    .id("chat-scroll-region")
                    .track_scroll(&self.chat_scroll)
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scrollbar()
                    .child(messages_content),
            )
            .child(composer_container)
    }
}
