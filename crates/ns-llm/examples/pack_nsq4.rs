use std::path::PathBuf;
use std::time::Instant;

use ns_llm::rwkv7::Rwkv7Llm;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let in_dir = PathBuf::from(
        args.next()
            .ok_or("uso: pack_nsq4 <dir_modelo> <saida.nsq4>")?,
    );
    let out_file = PathBuf::from(
        args.next()
            .ok_or("uso: pack_nsq4 <dir_modelo> <saida.nsq4>")?,
    );

    let t0 = Instant::now();
    let model = Rwkv7Llm::load_safetensors_dir(&in_dir, None)?;
    let vocab_path = in_dir.join(&model.config().vocab_file);
    let vocab_bin = std::fs::read(&vocab_path)?;
    println!(
        "Carregado e quantizado em {:.2}s ({:.2} MiB na RAM)",
        t0.elapsed().as_secs_f64(),
        model.total_weight_bytes() as f64 / (1024.0 * 1024.0)
    );

    let t1 = Instant::now();
    model.save_nsq4(&out_file, &vocab_bin)?;
    let size_mib = std::fs::metadata(&out_file)?.len() as f64 / (1024.0 * 1024.0);
    println!(
        "Gravado {} ({:.2} MiB) em {:.2}s",
        out_file.display(),
        size_mib,
        t1.elapsed().as_secs_f64()
    );

    let t2 = Instant::now();
    let mapped = Rwkv7Llm::load_nsq4(&out_file)?;
    println!(
        "Reaberto via mmap em {:.2} ms ({:.2} MiB)",
        t2.elapsed().as_secs_f64() * 1_000.0,
        mapped.total_weight_bytes() as f64 / (1024.0 * 1024.0)
    );
    Ok(())
}
