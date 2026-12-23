use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::Instant;

use ns_llm::ChatSamplingConfig;
use ns_llm::rwkv7::Rwkv7Llm;
use ns_llm::telemetry::LiveStepSnapshot;
use ns_llm::wkv_probe::ProbeControl;

const SYSTEM_PROMPT: &str = "You are a helpful, clear, and direct AI assistant. Answer the user naturally in the same language they use.";

#[derive(Debug, Clone)]
pub enum EngineCommand {
    Send {
        prompt: String,
        no_think: bool,
        greedy: bool,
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
        stopped_by_user: bool,
    },
    ResetDone {
        state_bytes: usize,
    },
    Error(String),
}

pub struct EngineHandle {
    pub tx: Sender<EngineCommand>,
    pub rx: Receiver<EngineEvent>,
    pub cancel: Arc<AtomicBool>,
    pub telemetry_active: Arc<AtomicBool>,
    pub probe_control: Arc<AtomicU32>,
}

pub fn spawn_engine(
    model_dir: String,
    initial_telemetry: bool,
    initial_probe: ProbeControl,
) -> EngineHandle {
    let (cmd_tx, cmd_rx) = mpsc::channel::<EngineCommand>();
    let (evt_tx, evt_rx) = mpsc::channel::<EngineEvent>();
    let cancel = Arc::new(AtomicBool::new(false));
    let telemetry_active = Arc::new(AtomicBool::new(initial_telemetry));
    let probe_control = Arc::new(AtomicU32::new(initial_probe.pack()));

    let cancel_worker = Arc::clone(&cancel);
    let telemetry_worker = Arc::clone(&telemetry_active);
    let probe_worker = Arc::clone(&probe_control);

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

        let mut session = match model.start_chat(Some(SYSTEM_PROMPT)) {
            Ok(s) => s,
            Err(err) => {
                let _ = evt_tx.send(EngineEvent::LoadError(format!(
                    "Falha ao iniciar sessao: {err}"
                )));
                return;
            }
        };
        session.set_no_think(true);
        session.set_probe_control(Some(probe_worker));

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
                EngineCommand::Reset => {
                    cancel_worker.store(false, Ordering::Relaxed);
                    match session.reset(Some(SYSTEM_PROMPT)) {
                        Ok(()) => {
                            let _ = evt_tx.send(EngineEvent::ResetDone {
                                state_bytes: session.state_bytes(),
                            });
                        }
                        Err(err) => {
                            let _ = evt_tx.send(EngineEvent::Error(err.to_string()));
                        }
                    }
                }
                EngineCommand::Send {
                    prompt,
                    no_think,
                    greedy,
                } => {
                    cancel_worker.store(false, Ordering::Relaxed);
                    session.set_no_think(no_think);

                    let mut sampling = ChatSamplingConfig::default();
                    sampling.max_new_tokens = 0; // sem limite artificial
                    if greedy {
                        sampling.temperature = 0.0;
                    }

                    let tx_chunk = evt_tx.clone();
                    let tx_tel = evt_tx.clone();
                    let res = session.send_message_streaming_controlled(
                        &prompt,
                        sampling,
                        Some(cancel_worker.as_ref()),
                        Some(telemetry_worker.as_ref()),
                        move |chunk| {
                            let _ = tx_chunk.send(EngineEvent::TokenChunk(chunk.to_owned()));
                        },
                        move |snap| {
                            let _ = tx_tel.send(EngineEvent::Telemetry(snap));
                        },
                    );

                    let stopped_by_user = cancel_worker.swap(false, Ordering::Relaxed);
                    match res {
                        Ok(stats) => {
                            let _ = evt_tx.send(EngineEvent::TurnDone {
                                prompt_tokens: stats.prompt_tokens,
                                generated_tokens: stats.generated_tokens,
                                elapsed_ms: stats.elapsed_ms,
                                total_tokens_seen: session.total_tokens_seen(),
                                state_bytes: stats.state_bytes,
                                ffn_sparsity: stats.ffn_sparsity_ratio,
                                stopped_by_user,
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
        cancel,
        telemetry_active,
        probe_control,
    }
}
