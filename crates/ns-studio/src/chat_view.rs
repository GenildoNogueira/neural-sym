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

use crate::state::{ChatMessage, MessageRole, StudioView};

impl StudioView {
    pub(crate) fn render_chat_pane(
        &self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let theme = cx.theme();
        let bg_user = theme.secondary;
        let bg_assistant = theme.muted;
        let border_col = theme.border;
        let fg_muted = theme.muted_foreground;
        let radius = theme.radius;
        let danger = theme.danger;

        let messages_content = if self.messages.is_empty() {
            v_flex()
                .flex_1()
                .items_center()
                .justify_center()
                .gap_2()
                .p_6()
                .child(
                    div()
                        .text_sm()
                        .font_semibold()
                        .child("RWKV-7 1.5B + ROSA-Speculative"),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(fg_muted)
                        .child("Envie uma mensagem abaixo. As respostas sao renderizadas em Markdown nativo e voce pode inspecionar o estado WKV-7 24×32 ao lado."),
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

                    let body_element = if msg.content.is_empty() {
                        div().text_sm().child("…").into_any_element()
                    } else if matches!(msg.role, MessageRole::Assistant) {
                        div()
                            .w_full()
                            .min_w_0()
                            .text_sm()
                            .child(
                                TextView::markdown(("msg-md", msg.id), msg.content.clone())
                                    .selectable(true),
                            )
                            .into_any_element()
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
                        card.max_w(relative(0.88))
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
                        card = card.child(div().text_xs().text_color(fg_muted).child(meta.clone()));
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
            .child(
                h_flex()
                    .w_full()
                    .p_3()
                    .gap_2()
                    .border_t_1()
                    .border_color(cx.theme().border)
                    .child(div().flex_1().min_w_0().child(Input::new(&self.input)))
                    .child(
                        Button::new("btn-send")
                            .primary()
                            .label(if self.is_generating {
                                "Gerando..."
                            } else {
                                "Enviar"
                            })
                            .disabled(self.is_loading || self.is_generating)
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.submit_prompt(window, cx);
                            })),
                    ),
            )
    }
}
