//! Benchmark de geração de código Rust (pass@1 com `rustc --test`).
//!
//! cargo run --release -p ns-llm --features custom-rwkv --example rust_code_bench -- \
//!     artifacts/rwkv7_g1_15b [--think] [--max-tokens N] [--temp T] [--top-p P] [--presence P] \
//!     [--runs N] [--timeout-secs N] [--out DIR]
//!
//! Resultados por tentativa:
//!   PASS          compilou e todos os testes passaram
//!   FAIL_TEST     compilou, algum teste falhou (a obs mostra a primeira asserção)
//!   FAIL_COMPILE  rustc recusou (a obs mostra o primeiro erro)
//!   TIMEOUT       o binário de teste passou do limite de tempo
//!   TRUNCATED     bateu o teto de tokens antes de fechar o código (ainda raciocinando ou cerca aberta)
//!   NO_CODE       terminou sem produzir nada que pareça código Rust
//!
//! ATENÇÃO: o código gerado roda NATIVO nesta máquina (com limite de tempo, ambiente limpo e
//! diretório de trabalho temporário, mas sem isolamento de disco/rede). Rode num ambiente descartável.

use std::env;
use std::error::Error;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use ns_llm::{ChatSamplingConfig, Rwkv7Llm};

struct RustTask {
    id: &'static str,
    prompt: &'static str,
    tests: &'static str,
}

const SYSTEM_PROMPT: &str = "You are a Rust programming assistant. Reply ONLY with valid Rust code inside a single ```rust code block. Do not include a main function or explanations.";

const TASKS: &[RustTask] = &[
    RustTask {
        id: "rust/two_sum",
        prompt: "Write a Rust function `pub fn two_sum(nums: &[i32], target: i32) -> Option<(usize, usize)>` that returns the indices (i, j) with i < j such that nums[i] + nums[j] == target, or None.",
        tests: r#"
#[cfg(test)]
mod bench_tests {
    use super::*;
    #[test]
    fn test_two_sum() {
        assert_eq!(two_sum(&[2, 7, 11, 15], 9), Some((0, 1)));
        assert_eq!(two_sum(&[3, 2, 4], 6), Some((1, 2)));
        assert_eq!(two_sum(&[1, 2, 3], 10), None);
    }
}
"#,
    },
    RustTask {
        id: "rust/is_palindrome",
        prompt: "Write a Rust function `pub fn is_palindrome(s: &str) -> bool` that checks if `s` is a palindrome ignoring ASCII case and non-alphanumeric characters.",
        tests: r#"
#[cfg(test)]
mod bench_tests {
    use super::*;
    #[test]
    fn test_is_palindrome() {
        assert!(is_palindrome("A man, a plan, a canal: Panama"));
        assert!(!is_palindrome("race a car"));
        assert!(is_palindrome(""));
    }
}
"#,
    },
    RustTask {
        id: "rust/fibonacci",
        prompt: "Write a Rust function `pub fn fibonacci(n: u32) -> u64` that returns the n-th Fibonacci number where fibonacci(0) == 0 and fibonacci(1) == 1.",
        tests: r#"
#[cfg(test)]
mod bench_tests {
    use super::*;
    #[test]
    fn test_fibonacci() {
        assert_eq!(fibonacci(0), 0);
        assert_eq!(fibonacci(1), 1);
        assert_eq!(fibonacci(10), 55);
        assert_eq!(fibonacci(20), 6765);
    }
}
"#,
    },
    RustTask {
        id: "rust/is_prime",
        prompt: "Write a Rust function `pub fn is_prime(n: u64) -> bool` that returns true if `n` is a prime number and false otherwise.",
        tests: r#"
#[cfg(test)]
mod bench_tests {
    use super::*;
    #[test]
    fn test_is_prime() {
        assert!(!is_prime(0));
        assert!(!is_prime(1));
        assert!(is_prime(2));
        assert!(is_prime(17));
        assert!(!is_prime(25));
        assert!(is_prime(97));
    }
}
"#,
    },
    RustTask {
        id: "rust/count_vowels",
        prompt: "Write a Rust function `pub fn count_vowels(s: &str) -> usize` that counts ASCII vowels (a, e, i, o, u, case-insensitive) in `s`.",
        tests: r#"
#[cfg(test)]
mod bench_tests {
    use super::*;
    #[test]
    fn test_count_vowels() {
        assert_eq!(count_vowels("Hello World"), 3);
        assert_eq!(count_vowels("AEIOUaeiou"), 10);
        assert_eq!(count_vowels("rhythm"), 0);
    }
}
"#,
    },
    RustTask {
        id: "rust/reverse_words",
        prompt: "Write a Rust function `pub fn reverse_words(s: &str) -> String` that reverses the order of whitespace-separated words and joins them with a single space.",
        tests: r#"
#[cfg(test)]
mod bench_tests {
    use super::*;
    #[test]
    fn test_reverse_words() {
        assert_eq!(reverse_words("the sky is blue"), "blue is sky the");
        assert_eq!(reverse_words("  hello   world  "), "world hello");
        assert_eq!(reverse_words(""), "");
    }
}
"#,
    },
    RustTask {
        id: "rust/merge_sorted",
        prompt: "Write a Rust function `pub fn merge_sorted(a: &[i32], b: &[i32]) -> Vec<i32>` that merges two sorted slices into a single sorted Vec<i32>.",
        tests: r#"
#[cfg(test)]
mod bench_tests {
    use super::*;
    #[test]
    fn test_merge_sorted() {
        assert_eq!(merge_sorted(&[1, 3, 5], &[2, 4, 6]), vec![1, 2, 3, 4, 5, 6]);
        assert_eq!(merge_sorted(&[], &[1, 2]), vec![1, 2]);
        assert_eq!(merge_sorted(&[1, 1], &[1]), vec![1, 1, 1]);
    }
}
"#,
    },
    RustTask {
        id: "rust/longest_common_prefix",
        prompt: "Write a Rust function `pub fn longest_common_prefix(strs: &[&str]) -> String` that returns the longest common prefix string amongst a slice of strings (or empty String if none).",
        tests: r#"
#[cfg(test)]
mod bench_tests {
    use super::*;
    #[test]
    fn test_lcp() {
        assert_eq!(longest_common_prefix(&["flower", "flow", "flight"]), "fl");
        assert_eq!(longest_common_prefix(&["dog", "racecar", "car"]), "");
        assert_eq!(longest_common_prefix(&[]), "");
    }
}
"#,
    },
    RustTask {
        id: "rust/valid_parentheses",
        prompt: "Write a Rust function `pub fn valid_parentheses(s: &str) -> bool` that checks if a string containing '(', ')', '{', '}', '[', ']' has valid balanced brackets.",
        tests: r#"
#[cfg(test)]
mod bench_tests {
    use super::*;
    #[test]
    fn test_valid_parens() {
        assert!(valid_parentheses("()[]{}"));
        assert!(valid_parentheses("({[]})"));
        assert!(!valid_parentheses("(]"));
        assert!(!valid_parentheses("([)]"));
        assert!(valid_parentheses(""));
    }
}
"#,
    },
    RustTask {
        id: "rust/fizzbuzz",
        prompt: r#"Write a Rust function `pub fn fizzbuzz(n: usize) -> Vec<String>` for 1..=n where multiples of 3 are "Fizz", multiples of 5 are "Buzz", multiples of both are "FizzBuzz", and others are the number as a String."#,
        tests: r#"
#[cfg(test)]
mod bench_tests {
    use super::*;
    #[test]
    fn test_fizzbuzz() {
        assert_eq!(
            fizzbuzz(5),
            vec!["1", "2", "Fizz", "4", "Buzz"]
        );
        assert_eq!(fizzbuzz(15)[14], "FizzBuzz");
    }
}
"#,
    },
];

const OUTPUT_CAP: u64 = 64 * 1024;
const COMPILE_TIMEOUT: Duration = Duration::from_secs(120);

// ------------------------------------------------------------------ classificação

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Status {
    Pass,
    FailTest,
    FailCompile,
    Timeout,
    Truncated,
    NoCode,
}

impl Status {
    const fn label(self) -> &'static str {
        match self {
            Status::Pass => "PASS",
            Status::FailTest => "FAIL_TEST",
            Status::FailCompile => "FAIL_COMPILE",
            Status::Timeout => "TIMEOUT",
            Status::Truncated => "TRUNCATED",
            Status::NoCode => "NO_CODE",
        }
    }
}

struct Extracted {
    code: String,
    /// `true` se a cerca fechou, ou se o modelo terminou sozinho (não bateu o teto de tokens).
    complete: bool,
}

/// Parte da resposta depois do raciocínio. `None` = ainda estava raciocinando quando o teto cortou.
fn split_answer(raw: &str, think_mode: bool, hit_limit: bool) -> Option<&str> {
    if let Some(i) = raw.find("</think>") {
        return Some(&raw[i + "</think>".len()..]);
    }
    if hit_limit && think_mode {
        return None;
    }
    Some(raw)
}

/// Todos os blocos ``` rust/rs/sem linguagem, com a marca de "fechado".
fn fenced_blocks(text: &str) -> Vec<(String, bool)> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find("```") {
        let after = &rest[start + 3..];
        let (info, body) = match after.find('\n') {
            Some(n) => (&after[..n], &after[n + 1..]),
            None => (after, ""),
        };
        let lang = info.trim().to_ascii_lowercase();
        let wanted = lang.is_empty() || lang == "rust" || lang == "rs";
        match body.find("```") {
            Some(end) => {
                if wanted {
                    out.push((body[..end].trim().to_owned(), true));
                }
                rest = &body[end + 3..];
            }
            None => {
                if wanted {
                    out.push((body.trim().to_owned(), false));
                }
                break;
            }
        }
    }
    out
}

fn extract_rust_code(answer: &str, hit_limit: bool) -> Option<Extracted> {
    let blocks = fenced_blocks(answer);
    if let Some((code, closed)) = blocks.iter().find(|(c, _)| c.contains("fn ")) {
        return Some(Extracted {
            code: code.clone(),
            complete: *closed || !hit_limit,
        });
    }
    if !answer.contains("```") && answer.contains("fn ") {
        return Some(Extracted {
            code: answer.trim().to_owned(),
            complete: !hit_limit,
        });
    }
    None
}

/// Decide, só pelo texto gerado, se há código utilizável ou qual falha de geração ocorreu.
fn classify_generation(raw: &str, think_mode: bool, hit_limit: bool) -> Result<String, Status> {
    let Some(answer) = split_answer(raw, think_mode, hit_limit) else {
        return Err(Status::Truncated);
    };
    match extract_rust_code(answer, hit_limit) {
        Some(e) if e.complete => Ok(e.code),
        Some(_) => Err(Status::Truncated),
        None if hit_limit => Err(Status::Truncated),
        None => Err(Status::NoCode),
    }
}

fn assemble_source(code: &str, tests: &str) -> String {
    format!("#![allow(dead_code)]\n{code}\n{tests}\n")
}

fn clip(s: &str, n: usize) -> String {
    let one_line = s.replace('\n', " ");
    if one_line.chars().count() <= n {
        one_line
    } else {
        let t: String = one_line.chars().take(n.saturating_sub(1)).collect();
        format!("{t}…")
    }
}

fn first_error_line(stderr: &str) -> String {
    stderr
        .lines()
        .find(|l| l.starts_with("error"))
        .map_or_else(|| clip(stderr.trim(), 90), |l| clip(l, 90))
}

fn first_panic_detail(out: &str) -> String {
    let all: Vec<&str> = out.lines().collect();
    if let Some(l) = all.iter().find(|l| l.trim_start().starts_with("assertion")) {
        return clip(l.trim(), 90);
    }
    all.iter()
        .find(|l| l.contains("panicked at"))
        .map_or_else(String::new, |l| clip(l.trim(), 90))
}

// ------------------------------------------------------------------ execução com limite de tempo

enum Outcome {
    Done {
        success: bool,
        stdout: String,
        stderr: String,
    },
    TimedOut,
}

fn spawn_reader<R: Read + Send + 'static>(pipe: Option<R>) -> mpsc::Receiver<Vec<u8>> {
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(p) = pipe {
            let _ = p.take(OUTPUT_CAP).read_to_end(&mut buf);
        }
        let _ = tx.send(buf);
    });
    rx
}

/// Roda `cmd` com limite de tempo. Nunca espera um neto que segure os canos abertos:
/// a saída é lida por threads e coletada com um prazo curto depois que o processo termina.
fn run_with_timeout(mut cmd: Command, limit: Duration) -> std::io::Result<Outcome> {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn()?;
    let rx_out = spawn_reader(child.stdout.take());
    let rx_err = spawn_reader(child.stderr.take());

    let start = Instant::now();
    loop {
        if let Some(status) = child.try_wait()? {
            let grace = Duration::from_millis(500);
            let stdout = String::from_utf8_lossy(&rx_out.recv_timeout(grace).unwrap_or_default())
                .into_owned();
            let stderr = String::from_utf8_lossy(&rx_err.recv_timeout(grace).unwrap_or_default())
                .into_owned();
            return Ok(Outcome::Done {
                success: status.success(),
                stdout,
                stderr,
            });
        }
        if start.elapsed() >= limit {
            let _ = child.kill();
            let _ = child.wait();
            return Ok(Outcome::TimedOut);
        }
        thread::sleep(Duration::from_millis(10));
    }
}

// ------------------------------------------------------------------ CLI

const VALUE_FLAGS: &[&str] = &[
    "--max-tokens",
    "--temp",
    "--top-p",
    "--presence",
    "--runs",
    "--timeout-secs",
    "--out",
];
const BOOL_FLAGS: &[&str] = &["--think"];

struct Cli {
    model_path: String,
    think: bool,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    presence: f32,
    runs: usize,
    timeout: Duration,
    out_dir: PathBuf,
}

fn value_of<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].as_str())
}

fn parse_cli(args: &[String]) -> Result<Cli, String> {
    let mut positional: Option<String> = None;
    let mut i = 1;
    while i < args.len() {
        let a = args[i].as_str();
        if VALUE_FLAGS.contains(&a) {
            if i + 1 >= args.len() {
                return Err(format!("{a} precisa de um valor"));
            }
            i += 2;
        } else if BOOL_FLAGS.contains(&a) {
            i += 1;
        } else if a.starts_with("--") {
            return Err(format!("opção desconhecida: {a}"));
        } else {
            if positional.is_none() {
                positional = Some(a.to_owned());
            }
            i += 1;
        }
    }
    let think = args.iter().any(|a| a == "--think");
    let num = |flag: &str| -> Result<Option<f64>, String> {
        value_of(args, flag)
            .map(|v| {
                v.parse::<f64>()
                    .map_err(|_| format!("valor inválido para {flag}: {v}"))
            })
            .transpose()
    };
    let max_default = if think { 2048 } else { 384 };
    Ok(Cli {
        model_path: positional.unwrap_or_else(|| "artifacts/rwkv7_g1_15b".to_owned()),
        think,
        max_tokens: num("--max-tokens")?.map_or(max_default, |v| v as usize),
        temperature: num("--temp")?.map_or(if think { 0.6 } else { 0.0 }, |v| v as f32),
        top_p: num("--top-p")?.map_or(if think { 0.9 } else { 1.0 }, |v| v as f32),
        presence: num("--presence")?.map_or(0.0, |v| v as f32),
        runs: num("--runs")?.map_or(1, |v| (v as usize).max(1)),
        timeout: Duration::from_secs(num("--timeout-secs")?.map_or(10, |v| v as u64).max(1)),
        out_dir: value_of(args, "--out")
            .map_or_else(|| env::temp_dir().join("ns_rust_code_bench"), PathBuf::from),
    })
}

fn load_model(path: &str) -> Result<Rwkv7Llm, Box<dyn Error>> {
    let p = Path::new(path);
    if p.is_file() && p.extension().is_some_and(|e| e == "nsq4") {
        Ok(Rwkv7Llm::load_nsq4(p)?)
    } else {
        Ok(Rwkv7Llm::load_dir(p)?)
    }
}

// ------------------------------------------------------------------ uma tentativa

struct Attempt {
    status: Status,
    obs: String,
}

/// Compila e roda os testes. Escreve os artefatos em `out_dir`.
fn judge(
    code: &str,
    tests: &str,
    stem: &str,
    out_dir: &Path,
    run_timeout: Duration,
) -> Result<Attempt, Box<dyn Error>> {
    let src_path = out_dir.join(format!("{stem}.rs"));
    let bin_path = out_dir.join(format!("{stem}.bin"));
    fs::write(&src_path, assemble_source(code, tests))?;

    let mut rustc = Command::new("rustc");
    rustc
        .args(["--edition", "2021", "--test", "-A", "warnings"])
        .arg(&src_path)
        .arg("-o")
        .arg(&bin_path);
    match run_with_timeout(rustc, COMPILE_TIMEOUT)? {
        Outcome::TimedOut => Ok(Attempt {
            status: Status::Timeout,
            obs: "rustc passou do limite".to_owned(),
        }),
        Outcome::Done {
            success: false,
            stderr,
            ..
        } => {
            fs::write(out_dir.join(format!("{stem}.compile.txt")), &stderr)?;
            Ok(Attempt {
                status: Status::FailCompile,
                obs: first_error_line(&stderr),
            })
        }
        Outcome::Done { success: true, .. } => {
            let mut run = Command::new(&bin_path);
            run.env_clear().current_dir(out_dir);
            let res = run_with_timeout(run, run_timeout)?;
            let _ = fs::remove_file(&bin_path);
            match res {
                Outcome::TimedOut => Ok(Attempt {
                    status: Status::Timeout,
                    obs: format!("> {}s", run_timeout.as_secs()),
                }),
                Outcome::Done { success: true, .. } => Ok(Attempt {
                    status: Status::Pass,
                    obs: String::new(),
                }),
                Outcome::Done {
                    success: false,
                    stdout,
                    stderr,
                } => {
                    let detail = first_panic_detail(&format!("{stdout}\n{stderr}"));
                    fs::write(
                        out_dir.join(format!("{stem}.run.txt")),
                        format!("{stdout}\n{stderr}"),
                    )?;
                    Ok(Attempt {
                        status: Status::FailTest,
                        obs: detail,
                    })
                }
            }
        }
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = env::args().collect();
    let cli = match parse_cli(&args) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("erro: {e}");
            eprintln!(
                "uso: rust_code_bench [MODELO] [--think] [--max-tokens N] [--temp T] [--top-p P] [--presence P] [--runs N] [--timeout-secs N] [--out DIR]"
            );
            std::process::exit(2);
        }
    };

    println!(
        "Carregando modelo: {} (think={}, max_tokens={}, temp={}, top_p={}, presence={}, runs={}, timeout={}s)",
        cli.model_path,
        cli.think,
        cli.max_tokens,
        cli.temperature,
        cli.top_p,
        cli.presence,
        cli.runs,
        cli.timeout.as_secs()
    );
    let t_load = Instant::now();
    let model = load_model(&cli.model_path)?;
    println!(
        "Modelo carregado em {:.2}s | artefatos em {}",
        t_load.elapsed().as_secs_f64(),
        cli.out_dir.display()
    );

    let mut session = model.start_chat(Some(SYSTEM_PROMPT))?;
    fs::create_dir_all(&cli.out_dir)?;

    let sampling = ChatSamplingConfig {
        temperature: cli.temperature,
        top_p: cli.top_p,
        presence_penalty: cli.presence,
        max_new_tokens: cli.max_tokens,
    };

    let mut counts = [0_usize; 6]; // Pass, FailTest, FailCompile, Timeout, Truncated, NoCode
    let (mut total_tokens, mut total_secs) = (0_usize, 0.0_f64);
    let mut tsv = String::from("task\trun\tstatus\ttokens\ttok_s\thit_limit\tobs\n");

    println!(
        "\n{:<27} {:<13} {:>6} {:>10}  {}",
        "Tarefa", "Resultado", "Tokens", "Vel.", "Obs"
    );
    println!("{:-<96}", "");

    for (idx, task) in TASKS.iter().enumerate() {
        for run in 0..cli.runs {
            session.reset(Some(SYSTEM_PROMPT))?;
            session.set_no_think(!cli.think);

            let mut raw = String::new();
            let t0 = Instant::now();
            let stats = session.send_message_streaming(task.prompt, sampling.clone(), |chunk| {
                raw.push_str(chunk)
            })?;
            let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
            let gen_toks = stats.generated_tokens;
            let hit_limit = gen_toks >= cli.max_tokens;
            total_tokens += gen_toks;
            total_secs += elapsed;
            let tok_s = (gen_toks as f64) / elapsed;

            let stem = format!("task_{idx:02}_run{run}");
            fs::write(cli.out_dir.join(format!("{stem}.raw.txt")), &raw)?;

            let attempt = match classify_generation(&raw, cli.think, hit_limit) {
                Ok(code) => judge(&code, task.tests, &stem, &cli.out_dir, cli.timeout)?,
                Err(status) => Attempt {
                    status,
                    obs: if status == Status::Truncated {
                        format!("teto de {} tokens", cli.max_tokens)
                    } else {
                        String::new()
                    },
                },
            };
            let slot = match attempt.status {
                Status::Pass => 0,
                Status::FailTest => 1,
                Status::FailCompile => 2,
                Status::Timeout => 3,
                Status::Truncated => 4,
                Status::NoCode => 5,
            };
            counts[slot] += 1;

            let name = if cli.runs > 1 {
                format!("{}#{}", task.id, run + 1)
            } else {
                task.id.to_owned()
            };
            println!(
                "{name:<27} {:<13} {gen_toks:>6} {tok_s:>7.1} t/s  {}",
                attempt.status.label(),
                attempt.obs
            );
            tsv.push_str(&format!(
                "{}\t{}\t{}\t{gen_toks}\t{tok_s:.1}\t{hit_limit}\t{}\n",
                task.id,
                run + 1,
                attempt.status.label(),
                attempt.obs.replace('\t', " ")
            ));
        }
    }
    fs::write(cli.out_dir.join("results.tsv"), tsv)?;

    let n = TASKS.len() * cli.runs;
    let [pass, fail_test, fail_compile, timeout, truncated, no_code] = counts;
    let judged = n - truncated - no_code;
    let compiled = pass + fail_test + timeout;
    let pct = |a: usize, b: usize| 100.0 * (a as f64) / (b.max(1) as f64);
    let avg_tok_s = if total_secs > 0.0 {
        (total_tokens as f64) / total_secs
    } else {
        0.0
    };

    println!("{:-<96}", "");
    println!(
        "pass@1 = {pass}/{n} ({:.1}%) | entre respostas completas = {pass}/{judged} ({:.1}%)",
        pct(pass, n),
        pct(pass, judged)
    );
    println!(
        "FAIL_TEST={fail_test} FAIL_COMPILE={fail_compile} TIMEOUT={timeout} TRUNCATED={truncated} ({:.0}%) NO_CODE={no_code} | compilou={compiled}/{judged}",
        pct(truncated, n)
    );
    println!(
        "media = {avg_tok_s:.1} tok/s | FFN skip = {:.1}% | tabela: {}",
        session.ffn_sparsity_ratio() * 100.0,
        cli.out_dir.join("results.tsv").display()
    );
    Ok(())
}

// ------------------------------------------------------------------ testes

#[cfg(test)]
mod tests {
    use super::*;

    const FENCED: &str = "```rust\npub fn f() -> i32 { 1 }\n```";

    #[test]
    fn closed_think_then_fenced_code() {
        let raw = format!("Hmm, vou pensar...\n</think>\n\n{FENCED}\n");
        assert_eq!(
            classify_generation(&raw, true, false).as_deref(),
            Ok("pub fn f() -> i32 { 1 }")
        );
    }

    #[test]
    fn think_cut_by_limit_is_truncated_not_compile_error() {
        let raw = "Hmm, o usuário quer fn two_sum... ```rust\nfn x() {}\n``` ainda pensando";
        assert_eq!(classify_generation(raw, true, true), Err(Status::Truncated));
    }

    #[test]
    fn code_inside_reasoning_is_ignored_when_answer_follows() {
        let raw = "rascunho ```rust\nfn ruim() {}\n```\n</think>\n```rust\nfn boa() {}\n```";
        assert_eq!(
            classify_generation(raw, true, false).as_deref(),
            Ok("fn boa() {}")
        );
    }

    #[test]
    fn unclosed_fence_is_truncated_only_if_limit_hit() {
        let raw = "```rust\npub fn f() -> i32 {\n    1";
        assert_eq!(
            classify_generation(raw, false, true),
            Err(Status::Truncated)
        );
        // terminou sozinho sem fechar a cerca: tenta compilar mesmo assim
        assert!(classify_generation(raw, false, false).is_ok());
    }

    #[test]
    fn unfenced_code_and_prose() {
        assert!(classify_generation("pub fn f() {}", false, false).is_ok());
        assert_eq!(
            classify_generation("Não sei fazer isso.", false, false),
            Err(Status::NoCode)
        );
        assert_eq!(
            classify_generation("blá blá sem fim", false, true),
            Err(Status::Truncated)
        );
    }

    #[test]
    fn language_tags_and_block_choice() {
        let raw = "```text\nsaída\n```\n```rs\nfn a() {}\n```\n```rust\nfn b() {}\n```";
        assert_eq!(
            classify_generation(raw, false, false).as_deref(),
            Ok("fn a() {}")
        );
        let only_other = "```python\ndef f(): pass\n```";
        assert_eq!(
            classify_generation(only_other, false, false),
            Err(Status::NoCode)
        );
    }

    #[test]
    fn error_and_panic_summaries() {
        let stderr =
            "warning: x\nerror[E0425]: cannot find value `y` in this scope\n --> a.rs:3:5\n";
        assert!(first_error_line(stderr).starts_with("error[E0425]"));
        let out = "running 1 test\nthread 'x' panicked at a.rs:9:9:\nassertion `left == right` failed\n  left: 1\n right: 2\n";
        assert!(first_panic_detail(out).starts_with("assertion `left == right`"));
    }

    #[test]
    fn cli_defaults_and_errors() {
        let a = |v: &[&str]| v.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();
        let c = parse_cli(&a(&["bench", "model"])).expect("cli");
        assert!(
            !c.think
                && c.max_tokens == 384
                && c.temperature == 0.0
                && c.presence == 0.0
                && c.runs == 1
        );
        let c = parse_cli(&a(&["bench", "--think", "m", "--runs", "5"])).expect("cli");
        assert!(
            c.think && c.max_tokens == 2048 && (c.temperature - 0.6).abs() < 1e-6 && c.runs == 5
        );
        assert_eq!(c.model_path, "m");
        assert!(parse_cli(&a(&["bench", "--nada"])).is_err());
        assert!(parse_cli(&a(&["bench", "--temp"])).is_err());
        assert!(parse_cli(&a(&["bench", "--temp", "x"])).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn timeout_kills_runaway_process_and_reports_exit_status() {
        let mut slow = Command::new("sh");
        slow.args(["-c", "sleep 5"]);
        let t = Instant::now();
        assert!(matches!(
            run_with_timeout(slow, Duration::from_millis(200)),
            Ok(Outcome::TimedOut)
        ));
        assert!(t.elapsed() < Duration::from_secs(3));

        let mut bad = Command::new("sh");
        bad.args(["-c", "echo oi; echo ruim >&2; exit 3"]);
        match run_with_timeout(bad, Duration::from_secs(5)) {
            Ok(Outcome::Done {
                success,
                stdout,
                stderr,
            }) => {
                assert!(!success && stdout.contains("oi") && stderr.contains("ruim"));
            }
            _ => panic!("esperava Done"),
        }
    }

    #[cfg(unix)]
    #[test]
    fn huge_output_does_not_deadlock() {
        let mut spam = Command::new("sh");
        spam.args(["-c", "yes | head -c 5000000"]);
        assert!(matches!(
            run_with_timeout(spam, Duration::from_secs(2)),
            Ok(Outcome::TimedOut | Outcome::Done { .. })
        ));
    }
}
