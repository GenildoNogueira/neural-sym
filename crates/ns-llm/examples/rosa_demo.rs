use std::path::PathBuf;
use std::time::Instant;

use ns_llm::rosa::{RosaAutomaton, RosaLogitBiasConfig};
use ns_llm::rwkv7::{Rwkv7Llm, Rwkv7State};

const RWKV_EOS: u32 = 0;

fn argmax_u32(logits: &[f32]) -> u32 {
    let mut best_idx = 0_usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in logits.iter().enumerate() {
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    u32::try_from(best_idx).unwrap_or(0)
}

/// Faz prefill de `prompt_ids[..len - 1]` usando `forward_hidden_chunk4`,
/// deixando o último token pronto para ser processado no primeiro passo do decode.
fn prefill_all_but_last(
    model: &Rwkv7Llm,
    prompt_ids: &[u32],
    state: &mut Rwkv7State,
) -> Result<(), Box<dyn std::error::Error>> {
    let n = prompt_ids.len().saturating_sub(1);
    let d = model.config().d_model;
    let mut x0 = vec![0.0_f32; d];
    let mut x1 = vec![0.0_f32; d];
    let mut x2 = vec![0.0_f32; d];
    let mut x3 = vec![0.0_f32; d];

    let mut i = 0_usize;
    while i + 4 <= n {
        let chunk = [
            usize::try_from(prompt_ids[i])?,
            usize::try_from(prompt_ids[i + 1])?,
            usize::try_from(prompt_ids[i + 2])?,
            usize::try_from(prompt_ids[i + 3])?,
        ];
        model.forward_hidden_chunk4(chunk, state, [&mut x0, &mut x1, &mut x2, &mut x3])?;
        i += 4;
    }
    while i < n {
        model.forward_hidden(usize::try_from(prompt_ids[i])?, state)?;
        i += 1;
    }
    Ok(())
}

/// Decode greedy 1-a-1 (com viés ROSA opcional).
fn decode_greedy(
    model: &Rwkv7Llm,
    prompt_ids: &[u32],
    max_new: usize,
    rosa_bias: Option<RosaLogitBiasConfig>,
) -> Result<(Vec<u32>, f64, usize), Box<dyn std::error::Error>> {
    let mut state = Rwkv7State::new(model.config());
    prefill_all_but_last(model, prompt_ids, &mut state)?;

    let mut rosa = RosaAutomaton::with_capacity(prompt_ids.len() + max_new);
    let mut last_match = rosa.extend_tokens(prompt_ids);
    let mut cur_tok = *prompt_ids.last().ok_or("prompt vazio")?;
    let mut logits = vec![0.0_f32; model.config().vocab_size];
    let mut out = Vec::with_capacity(max_new);
    let mut biased_steps = 0_usize;

    let t0 = Instant::now();
    for _ in 0..max_new {
        model.forward_hidden(usize::try_from(cur_tok)?, &mut state)?;
        model.project_head_into(&mut state, &mut logits)?;
        if let Some(cfg) = rosa_bias
            && cfg.apply_to_logits(last_match, &mut logits) > 0.0
        {
            biased_steps += 1;
        }
        let next = argmax_u32(&logits);
        out.push(next);
        if next == RWKV_EOS {
            break;
        }
        last_match = rosa.push(next);
        cur_tok = next;
    }
    let elapsed_s = t0.elapsed().as_secs_f64();
    Ok((out, elapsed_s, biased_steps))
}

#[derive(Debug, Default)]
struct SpecStats {
    draft_attempts: usize,
    draft_tokens_proposed: usize,
    draft_tokens_accepted: usize,
    full_accepts: usize,
    normal_steps: usize,
}

/// Decode greedy com ROSA-Speculative Decoding validado em lote via `forward_hidden_chunk4`.
/// Preserva 100% da saída exata do decode greedy 1-a-1.
fn decode_speculative_rosa(
    model: &Rwkv7Llm,
    prompt_ids: &[u32],
    max_new: usize,
    min_match_len: usize,
) -> Result<(Vec<u32>, f64, SpecStats), Box<dyn std::error::Error>> {
    let mut state = Rwkv7State::new(model.config());
    prefill_all_but_last(model, prompt_ids, &mut state)?;

    let mut rosa = RosaAutomaton::with_capacity(prompt_ids.len() + max_new);
    let mut last_match = rosa.extend_tokens(prompt_ids);
    let mut cur_tok = *prompt_ids.last().ok_or("prompt vazio")?;

    let d = model.config().d_model;
    let mut x0 = vec![0.0_f32; d];
    let mut x1 = vec![0.0_f32; d];
    let mut x2 = vec![0.0_f32; d];
    let mut x3 = vec![0.0_f32; d];
    let v = model.config().vocab_size;
    let mut logits = vec![0.0_f32; v];
    let mut l0 = vec![0.0_f32; v];
    let mut l1 = vec![0.0_f32; v];
    let mut l2 = vec![0.0_f32; v];
    let mut l3 = vec![0.0_f32; v];

    let mut out = Vec::with_capacity(max_new);
    let mut stats = SpecStats::default();
    let mut draft = [0_u32; 3];

    let t0 = Instant::now();
    while out.len() < max_new {
        let rem = max_new - out.len();
        let can_spec =
            rem >= 4 && rosa.propose_draft(last_match, min_match_len, &mut draft) == 3;

        if !can_spec {
            stats.normal_steps += 1;
            model.forward_hidden(usize::try_from(cur_tok)?, &mut state)?;
            model.project_head_into(&mut state, &mut logits)?;
            let next = argmax_u32(&logits);
            out.push(next);
            if next == RWKV_EOS {
                break;
            }
            last_match = rosa.push(next);
            cur_tok = next;
            continue;
        }

        stats.draft_attempts += 1;
        stats.draft_tokens_proposed += 3;
        let [d0, d1, d2] = draft;
        let backup = state.clone();

        model.forward_hidden_chunk4(
            [
                usize::try_from(cur_tok)?,
                usize::try_from(d0)?,
                usize::try_from(d1)?,
                usize::try_from(d2)?,
            ],
            &mut state,
            [&mut x0, &mut x1, &mut x2, &mut x3],
        )?;
        model.project_hidden_chunk4_into(
            [&x0, &x1, &x2, &x3],
            [&mut l0, &mut l1, &mut l2, &mut l3],
        )?;

        let t0_pred = argmax_u32(&l0);
        if t0_pred != d0 {
            out.push(t0_pred);
            if t0_pred == RWKV_EOS {
                break;
            }
            state = backup;
            model.forward_hidden(usize::try_from(cur_tok)?, &mut state)?;
            last_match = rosa.push(t0_pred);
            cur_tok = t0_pred;
            continue;
        }

        // d0 aceito!
        stats.draft_tokens_accepted += 1;
        out.push(d0);
        if d0 == RWKV_EOS {
            break;
        }

        let t1_pred = argmax_u32(&l1);
        if t1_pred != d1 {
            out.push(t1_pred);
            if t1_pred == RWKV_EOS {
                break;
            }
            state = backup;
            model.forward_hidden(usize::try_from(cur_tok)?, &mut state)?;
            model.forward_hidden(usize::try_from(d0)?, &mut state)?;
            let _ = rosa.push(d0);
            last_match = rosa.push(t1_pred);
            cur_tok = t1_pred;
            continue;
        }

        // d1 aceito!
        stats.draft_tokens_accepted += 1;
        out.push(d1);
        if d1 == RWKV_EOS {
            break;
        }

        let t2_pred = argmax_u32(&l2);
        if t2_pred != d2 {
            out.push(t2_pred);
            if t2_pred == RWKV_EOS {
                break;
            }
            state = backup;
            model.forward_hidden(usize::try_from(cur_tok)?, &mut state)?;
            model.forward_hidden(usize::try_from(d0)?, &mut state)?;
            model.forward_hidden(usize::try_from(d1)?, &mut state)?;
            let _ = rosa.push(d0);
            let _ = rosa.push(d1);
            last_match = rosa.push(t2_pred);
            cur_tok = t2_pred;
            continue;
        }

        // Todos os 3 tokens de rascunho aceitos -> zero rollback + 4º token bônus t3!
        stats.draft_tokens_accepted += 1;
        stats.full_accepts += 1;
        out.push(d2);
        if d2 == RWKV_EOS {
            break;
        }

        let t3_pred = argmax_u32(&l3);
        out.push(t3_pred);
        if t3_pred == RWKV_EOS {
            break;
        }

        let _ = rosa.push(d0);
        let _ = rosa.push(d1);
        let _ = rosa.push(d2);
        last_match = rosa.push(t3_pred);
        cur_tok = t3_pred;
    }

    let elapsed_s = t0.elapsed().as_secs_f64();
    Ok((out, elapsed_s, stats))
}

fn build_niah_prompt() -> String {
    let mut s = String::from(
        "Registro oficial de configuracao:\n\
         Chave secreta do servidor principal: NS-8472-QX-919-ALPHA\n\
         Porta de telemetria interna: 59431\n\n\
         Notas operacionais historicas:\n",
    );
    let fillers = [
        "O agendador de tarefas revisou a fila de sincronizacao e registrou latencia estavel nos nos regionais sem necessidade de migracao imediata.\n",
        "Durante a janela de manutencao preventiva, os discos NVMe passaram por verificacao de integridade e mantiveram temperatura abaixo de cinquenta graus.\n",
        "A equipe de arquitetura avaliou o consumo de memoria em sessoes simultaneas e confirmou que o estado recorrente permaneceu constante ao longo do dia.\n",
        "Os relatorios diarios de auditoria foram arquivados em formato compacto com alinhamento de sessenta e quatro bytes para leitura direta via mmap.\n",
        "As consultas analiticas do painel administrativo responderam dentro do orcamento previsto mesmo durante picos de trafego no fim da tarde.\n",
    ];
    for i in 0..45_usize {
        s.push_str(&format!("[Log #{:03}] {}", i + 1, fillers[i % fillers.len()]));
    }
    s.push_str(
        "\nTarefa: repita exatamente a linha da chave secreta do servidor principal.\n\
         Chave secreta do servidor principal:",
    );
    s
}

fn build_speculative_prompt() -> String {
    String::from(
        "Configuracao original do cluster:\n\
         ```toml\n\
         [cluster]\n\
         name = \"neurosym-edge-br\"\n\
         max_concurrent_agents = 32\n\
         state_precision = \"f32\"\n\
         quantization = \"q4_32\"\n\
         asvd_rank = 64\n\
         asvd_top_k = 2048\n\
         mmap_zero_copy = true\n\
         vocab_size = 65536\n\
         ```\n\n\
         Repita exatamente o bloco TOML acima sem alterar nenhuma linha:\n\
         ```toml\n\
         [cluster]\n",
    )
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model_path = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("artifacts/rwkv7_g1_15b"));

    let t_load = Instant::now();
    let model = Rwkv7Llm::load_dir(&model_path)?;
    println!(
        "Modelo carregado de {} em {:.2} ms ({:.2} MiB)\n",
        model_path.display(),
        t_load.elapsed().as_secs_f64() * 1_000.0,
        model.total_weight_bytes() as f64 / (1024.0 * 1024.0)
    );

    // =========================================================================
    // EXPERIMENTO 1: NIAH com vies de logits (NAO lossless) ("Agulha no Palheiro") — Sem ROSA vs. Com ROSA-Bias
    // =========================================================================
    let niah_prompt = build_niah_prompt();
    let niah_ids = model.tok_trie().greedy_tokenize(niah_prompt.as_bytes());
    println!("=========================================================================");
    println!(
        "EXPERIMENTO 1: NIAH (prompt = {} tokens | alvo: ' NS-8472-QX-919-ALPHA')",
        niah_ids.len()
    );
    println!("=========================================================================");

    let (base_niah, base_niah_s, _) = decode_greedy(&model, &niah_ids, 20, None)?;
    let base_niah_txt = model.tok_trie().decode_str(&base_niah);
    println!(
        "[SEM ROSA] ({:.1} tok/s) -> {:?}",
        base_niah.len() as f64 / base_niah_s,
        base_niah_txt
    );

    let bias_cfg = RosaLogitBiasConfig {
        min_match_len: 4,
        base_bias: 4.5,
        per_extra_token: 1.5,
        max_bias: 12.0,
    };
    let (rosa_niah, rosa_niah_s, biased_steps) =
        decode_greedy(&model, &niah_ids, 20, Some(bias_cfg))?;
    let rosa_niah_txt = model.tok_trie().decode_str(&rosa_niah);
    println!(
        "[COM ROSA] ({:.1} tok/s | {} passos com bias) -> {:?}\n",
        rosa_niah.len() as f64 / rosa_niah_s,
        biased_steps,
        rosa_niah_txt
    );

    // =========================================================================
    // EXPERIMENTO 2: ROSA-Speculative Decoding (100% paridade com RWKV-7 puro)
    // =========================================================================
    let spec_prompt = build_speculative_prompt();
    let spec_ids = model.tok_trie().greedy_tokenize(spec_prompt.as_bytes());
    println!("=========================================================================");
    println!(
        "EXPERIMENTO 2: ROSA-Speculative Decoding via chunk4 (lossless) (prompt = {} tokens)",
        spec_ids.len()
    );
    println!("=========================================================================");

    let (base_spec, base_spec_s, _) = decode_greedy(&model, &spec_ids, 64, None)?;
    let base_tps = base_spec.len() as f64 / base_spec_s;

    let (rosa_spec, rosa_spec_s, stats) = decode_speculative_rosa(&model, &spec_ids, 64, 3)?;
    let rosa_tps = rosa_spec.len() as f64 / rosa_spec_s;

    let exact_parity = base_spec == rosa_spec;
    let accept_pct = if stats.draft_tokens_proposed > 0 {
        100.0 * stats.draft_tokens_accepted as f64 / stats.draft_tokens_proposed as f64
    } else {
        0.0
    };

    println!(
        "[SEM ROSA (1-a-1)]    {} tokens em {:.3}s = {:.1} tok/s",
        base_spec.len(),
        base_spec_s,
        base_tps
    );
    println!(
        "[COM ROSA (chunk4)]   {} tokens em {:.3}s = {:.1} tok/s  ({:.2}x speedup)",
        rosa_spec.len(),
        rosa_spec_s,
        rosa_tps,
        rosa_tps / base_tps
    );
    println!(
        "Paridade bit-a-bit: {} | tentativas={} | aceitos={}/{} ({:.1}%) | full-4={} | passos normais={}",
        exact_parity,
        stats.draft_attempts,
        stats.draft_tokens_accepted,
        stats.draft_tokens_proposed,
        accept_pct,
        stats.full_accepts,
        stats.normal_steps
    );
    println!(
        "\nSaida gerada:\n{}",
        model.tok_trie().decode_str(&rosa_spec)
    );

    Ok(())
}
