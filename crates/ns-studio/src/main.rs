use gpui_kit::component::{Theme, ThemeMode};
use gpui_kit::*;

mod chat_view;
mod engine;
mod state;
mod xray_view;

fn main() {
    let model_dir = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "artifacts/rwkv7_g1_15b".to_owned());

    gpui_kit::application()
        .with_assets(gpui_kit::assets::Assets)
        .run(move |cx| {
            gpui_kit::init(cx);
            Theme::change(ThemeMode::Dark, None, cx);

            gpui_kit::open_window(WindowOptions::default(), cx, move |window, cx| {
                cx.new(|cx| state::StudioView::new(model_dir.clone(), window, cx))
            })
            .detach();
        });
}
