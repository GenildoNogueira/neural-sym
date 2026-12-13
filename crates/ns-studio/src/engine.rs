use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::Instant;

use ns_llm::ChatSamplingConfig;
use ns_llm::rwkv7::Rwkv7Llm;
use ns_llm::telemetry::LiveStepSnapshot;

#[derive(Debug, Clone)]
pub enum EngineCommand {
    Send {
        prompt: String,
        no_think: bool,
        greedy: bool,
        max_tokens: usize,
        telemetry_enabled: bool,
    },
    Reset,
}

#[derive(Debug, Clone)]
pub enum EngineEvent {
    Loaded {
        model_path: String,
        load_ms: f64,
        weight_bytes: usize,
        state_bytes: usize,
        n_layers: usize,
        n_heads: usize,
        d_model: usize,
    },
    LoadError(String),
    TokenChunk(String),
    Telemetry(LiveStepSnapshot),
    TurnDone {
        prompt_tokens: usize,
        generated_tokens: usize,
        elapsed_ms: f64,
        total_tokens_seen: usize,
        state_bytes: usize,
        ffn_sparsity: Option<f64>,
    },
    ResetDone {
        state_bytes: usize,
    },
    Error(String),
}

pub struct EngineHandle {
    pub tx: Sender<EngineCommand>,
    pub rx: Receiver<EngineEvent>,
}

pub fn spawn_engine(model_dir: String) -> EngineHandle {
    let (cmd_tx, cmd_rx) = mpsc::channel::<EngineCommand>();
    let (evt_tx, evt_rx) = mpsc::channel::<EngineEvent>();

    thread::spawn(move || {
        let path = PathBuf::from(&model_dir);
        let t0 = Instant::now();
        let model = match Rwkv7Llm::load_dir(&path) {
            Ok(m) => m,
            Err(err) => {
                let _ = evt_tx.send(EngineEvent::LoadError(format!(
                    "Falha ao carregar {}: {err}",
                    path.display()
                )));
                return;
            }
        };
        let load_ms = t0.elapsed().as_secs_f64() * 1_000.0;

        let sys_prompt = "You are a helpful, clear, and direct AI assistant. Answer the user naturally in the same language they use.";
        let mut session = match model.start_chat(Some(sys_prompt)) {
            Ok(s) => s,
            Err(err) => {
                let _ = evt_tx.send(EngineEvent::LoadError(format!(
                    "Falha ao iniciar sessao: {err}"
                )));
                return;
            }
        };
        session.set_no_think(true);

        let cfg = model.config();
        let n_heads = cfg.d_model / cfg.head_dim.max(1);
        let _ = evt_tx.send(EngineEvent::Loaded {
            model_path: model_dir,
            load_ms,
            weight_bytes: model.total_weight_bytes(),
            state_bytes: session.state_bytes(),
            n_layers: cfg.n_layers,
            n_heads,
            d_model: cfg.d_model,
        });

        while let Ok(cmd) = cmd_rx.recv() {
            match cmd {
                EngineCommand::Reset => match session.reset(None) {
                    Ok(()) => {
                        let _ = evt_tx.send(EngineEvent::ResetDone {
                            state_bytes: session.state_bytes(),
                        });
                    }
                    Err(err) => {
                        let _ = evt_tx.send(EngineEvent::Error(err.to_string()));
                    }
                },
                EngineCommand::Send {
                    prompt,
                    no_think,
                    greedy,
                    max_tokens,
                    telemetry_enabled,
                } => {
                    session.set_no_think(no_think);
                    let mut sampling = ChatSamplingConfig::default();
                    sampling.max_new_tokens = max_tokens.max(1);
                    sampling.presence_penalty = 0.25;
                    if greedy {
                        sampling.temperature = 0.0;
                    }

                    let tx_chunk = evt_tx.clone();
                    let res = if telemetry_enabled {
                        let tx_tel = evt_tx.clone();
                        session.send_message_streaming_with_telemetry(
                            &prompt,
                            sampling,
                            move |chunk| {
                                let _ = tx_chunk.send(EngineEvent::TokenChunk(chunk.to_owned()));
                            },
                            move |snap| {
                                let _ = tx_tel.send(EngineEvent::Telemetry(snap));
                            },
                        )
                    } else {
                        session.send_message_streaming(&prompt, sampling, move |chunk| {
                            let _ = tx_chunk.send(EngineEvent::TokenChunk(chunk.to_owned()));
                        })
                    };

                    match res {
                        Ok(stats) => {
                            let _ = evt_tx.send(EngineEvent::TurnDone {
                                prompt_tokens: stats.prompt_tokens,
                                generated_tokens: stats.generated_tokens,
                                elapsed_ms: stats.elapsed_ms,
                                total_tokens_seen: session.total_tokens_seen(),
                                state_bytes: stats.state_bytes,
                                ffn_sparsity: stats.ffn_sparsity_ratio,
                            });
                        }
                        Err(err) => {
                            let _ = evt_tx.send(EngineEvent::Error(err.to_string()));
                        }
                    }
                }
            }
        }
    });

    EngineHandle {
        tx: cmd_tx,
        rx: evt_rx,
    }
}
