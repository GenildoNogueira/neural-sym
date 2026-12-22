use std::env;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use ns_llm::{ChatSamplingConfig, Rwkv7ChatSession, Rwkv7Llm};
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize)]
struct ChatRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMsg>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    stream: Option<bool>,
}

#[derive(Deserialize)]
struct ChatMsg {
    role: String,
    content: String,
}

fn load_model(path: &str) -> Result<Rwkv7Llm, Box<dyn std::error::Error>> {
    let p = Path::new(path);
    if p.is_file() && p.extension().is_some_and(|e| e == "nsq4") {
        Ok(Rwkv7Llm::load_nsq4(p)?)
    } else {
        Ok(Rwkv7Llm::load_dir(p)?)
    }
}

fn write_json(stream: &mut TcpStream, status: &str, body: &serde_json::Value) -> std::io::Result<()> {
    let bytes = serde_json::to_vec(body).unwrap_or_default();
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        bytes.len()
    )?;
    stream.write_all(&bytes)?;
    stream.flush()
}

fn handle_client(
    mut stream: TcpStream,
    session: &mut Rwkv7ChatSession<'_>,
    no_think: bool,
) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line)? == 0 {
        return Ok(());
    }
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Ok(());
    }
    let (method, path) = (parts[0], parts[1]);

    let mut content_length = 0_usize;
    loop {
        let mut line = String::new();
        reader.read_line(&mut line)?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
            }
        }
    }

    if method == "GET" && path == "/health" {
        return write_json(&mut stream, "200 OK", &json!({"status": "ok"}));
    }
    if method == "GET" && path == "/v1/models" {
        return write_json(
            &mut stream,
            "200 OK",
            &json!({
                "object": "list",
                "data": [{ "id": "rwkv7-1.5b", "object": "model", "owned_by": "ns-llm" }]
            }),
        );
    }
    if method != "POST" || path != "/v1/chat/completions" {
        return write_json(&mut stream, "404 Not Found", &json!({"error": "not found"}));
    }

    let mut body_bytes = vec![0_u8; content_length];
    reader.read_exact(&mut body_bytes)?;
    let req: ChatRequest = match serde_json::from_slice(&body_bytes) {
        Ok(r) => r,
        Err(e) => {
            return write_json(
                &mut stream,
                "400 Bad Request",
                &json!({"error": format!("invalid json: {e}")}),
            );
        }
    };

    let system_prompt = req
        .messages
        .iter()
        .find(|m| m.role == "system")
        .map(|m| m.content.as_str());
    let user_prompt = req
        .messages
        .iter()
        .filter(|m| m.role != "system")
        .map(|m| format!("{}: {}", m.role, m.content))
        .collect::<Vec<_>>()
        .join("\n");

    if let Err(e) = session.reset(system_prompt) {
        return write_json(
            &mut stream,
            "500 Internal Server Error",
            &json!({"error": format!("reset failed: {e}")}),
        );
    }
    session.set_no_think(no_think);

    let temp = req.temperature.unwrap_or(0.0);
    let max_tok = req.max_tokens.unwrap_or(512);
    let mut sampling = ChatSamplingConfig::default();
    sampling.temperature = temp;
    sampling.max_new_tokens = max_tok;
    sampling.top_p = 1.0;

    let model_name = req.model.unwrap_or_else(|| "rwkv7-1.5b".to_owned());
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let is_stream = req.stream.unwrap_or(false);
    let t0 = Instant::now();

    if is_stream {
        write!(
            stream,
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"
        )?;
        stream.flush()?;
        let res = session.send_message_streaming(&user_prompt, sampling, |chunk| {
            let payload = json!({
                "id": format!("chatcmpl-{created}"),
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{ "index": 0, "delta": { "content": chunk }, "finish_reason": null }]
            });
            let _ = write!(stream, "data: {payload}\n\n");
            let _ = stream.flush();
        });
        let _ = write!(stream, "data: [DONE]\n\n");
        let _ = stream.flush();
        if let Ok(stats) = res {
            let secs = t0.elapsed().as_secs_f64().max(1e-6);
            println!(
                "[SSE] gen={} tok | {:.1} tok/s | FFN skip={:.1}%",
                stats.generated_tokens,
                (stats.generated_tokens as f64) / secs,
                session.ffn_sparsity_ratio() * 100.0
            );
        }
        return Ok(());
    }

    let mut reply = String::new();
    match session.send_message_streaming(&user_prompt, sampling, |chunk| reply.push_str(chunk)) {
        Ok(stats) => {
            let secs = t0.elapsed().as_secs_f64().max(1e-6);
            let gen_toks = stats.generated_tokens;
            let prompt_toks = stats.prompt_tokens;
            println!(
                "[POST] prompt={prompt_toks} gen={gen_toks} | {:.1} tok/s | FFN skip={:.1}%",
                (gen_toks as f64) / secs,
                session.ffn_sparsity_ratio() * 100.0
            );
            write_json(
                &mut stream,
                "200 OK",
                &json!({
                    "id": format!("chatcmpl-{created}"),
                    "object": "chat.completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{
                        "index": 0,
                        "message": { "role": "assistant", "content": reply },
                        "finish_reason": "stop"
                    }],
                    "usage": {
                        "prompt_tokens": prompt_toks,
                        "completion_tokens": gen_toks,
                        "total_tokens": prompt_toks + gen_toks
                    }
                }),
            )
        }
        Err(e) => write_json(
            &mut stream,
            "500 Internal Server Error",
            &json!({"error": format!("inference failed: {e}")}),
        ),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    let model_path = args
        .get(1)
        .map(String::as_str)
        .unwrap_or("artifacts/rwkv7_g1_15b");
    let port: u16 = args
        .windows(2)
        .find(|w| w[0] == "--port")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(8080);
    let no_think = !args.iter().any(|a| a == "--think");

    println!("Carregando modelo: {model_path} (no_think={no_think})...");
    let model = load_model(model_path)?;
    let mut session = model.start_chat(None)?;

    let addr = format!("127.0.0.1:{port}");
    let listener = TcpListener::bind(&addr)?;
    println!("Servidor OpenAI-compatible pronto em http://{addr}/v1/chat/completions");

    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                if let Err(e) = handle_client(stream, &mut session, no_think) {
                    eprintln!("[WARN] erro na conexao: {e}");
                }
            }
            Err(e) => eprintln!("[WARN] accept falhou: {e}"),
        }
    }
    Ok(())
}
