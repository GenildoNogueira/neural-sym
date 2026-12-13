use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

use ns_llm::ChatSamplingConfig;
use ns_llm::rwkv7::Rwkv7Llm;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let mut model_path = PathBuf::from("artifacts/rwkv7_g1_15b");
    let mut no_think = true;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--think" => no_think = false,
            "--no-think" => no_think = true,
            _ => model_path = PathBuf::from(arg),
        }
    }

    let model_name = model_path
        .file_name()
        .map_or_else(|| "RWKV-7".to_owned(), |n| n.to_string_lossy().into_owned());
    let t_load = Instant::now();
    let model = Rwkv7Llm::load_dir(&model_path)?;
    println!(
        "{} carregado de {} em {:.2} ms ({:.2} MiB | estado O(1): {:.1} KiB)",
        model_name,
        model_path.display(),
        t_load.elapsed().as_secs_f64() * 1_000.0,
        model.total_weight_bytes() as f64 / (1024.0 * 1024.0),
        model.start_chat(None)?.state_bytes() as f64 / 1024.0,
    );
    println!("Comandos: /reset | /nothink | /think | /greedy | /sample | /max <N> | /quit\n");

    let mut session = model.start_chat(None)?;
    session.set_no_think(no_think);

    let mut sampling = ChatSamplingConfig::default();
    sampling.max_new_tokens = 256;

    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut line = String::new();

    loop {
        print!("Voce> ");
        stdout.flush()?;
        line.clear();
        if stdin.lock().read_line(&mut line)? == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        match trimmed {
            "/quit" | "/exit" => break,
            "/reset" => {
                session.reset(None)?;
                println!("[sessao resetada: estado O(1) + ROSA limpos]\n");
                continue;
            }
            "/nothink" => {
                session.set_no_think(true);
                println!("[modo] no_think ativado (respostas diretas)\n");
                continue;
            }
            "/think" => {
                session.set_no_think(false);
                println!("[modo] think ativado\n");
                continue;
            }
            "/greedy" => {
                sampling.temperature = 0.0;
                println!("[modo] greedy (temperature = 0.0)");
                println!();
                continue;
            }
            "/sample" => {
                let max_tok = sampling.max_new_tokens;
                sampling = ChatSamplingConfig::default();
                sampling.max_new_tokens = max_tok;
                println!("[modo] amostragem padrao restaurada\n");
                continue;
            }
            _ if trimmed.starts_with("/max ") => {
                if let Ok(n) = trimmed.trim_start_matches("/max ").trim().parse::<usize>() {
                    sampling.max_new_tokens = n.max(1);
                    println!("[config] max_new_tokens = {}\n", sampling.max_new_tokens);
                } else {
                    println!("[uso] /max 512\n");
                }
                continue;
            }
            _ => {}
        }

        print!("RWKV> ");
        stdout.flush()?;

        let stats = session.send_message_streaming(trimmed, sampling, |chunk| {
            print!("{chunk}");
            let _ = io::stdout().flush();
        })?;

        let tps = if stats.elapsed_ms > 0.0 {
            stats.generated_tokens as f64 / (stats.elapsed_ms / 1_000.0)
        } else {
            0.0
        };
        let sparsity_pct = stats.ffn_sparsity_ratio.unwrap_or(0.0) * 100.0;
        println!(
            "\n[prompt={} tok | gen={} tok | {:.1} tok/s ({:.0} ms total) | ctx={} tok | estado={:.1} KiB | FFN skip={:.1}%]\n",
            stats.prompt_tokens,
            stats.generated_tokens,
            tps,
            stats.elapsed_ms,
            session.total_tokens_seen(),
            stats.state_bytes as f64 / 1024.0,
            sparsity_pct,
        );
    }

    Ok(())
}
