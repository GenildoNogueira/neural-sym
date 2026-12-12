#!/usr/bin/env python3
"""
Calcula os fatores ASVD (V_r [r, d], U_r [ffn, r]) para `blocks.{i}.cm.key`
diretamente a partir de um diretório convertido do NeuroSym (`config.json`,
`vocab.bin`, `model.safetensors`) e gera um diretório pronto com ASVD ativo.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

NEG_EXP_NEG_HALF = -math.exp(-0.5)

MIXED_CALIB_CORPUS = """
A otimização de inferência de modelos recorrentes em CPU depende diretamente da largura de banda
de memória RAM e da taxa de acerto nas caches L1, L2 e L3. No RWKV-7, o estado recorrente tem
tamanho O(1) em relação ao comprimento do contexto, eliminando o crescimento linear do KV-Cache.
Na etapa de Channel-Mixing, a ativação ReLU ao quadrado produz alta esparsidade natural: mais de
85% das dimensões intermediárias zeram antes da multiplicação pela matriz ffn.value.

In Rust systems programming, keeping hot loops allocation-free with Box<[f32]> slices and explicit
AVX2/FMA intrinsics avoids heap churn and maximizes sustained memory throughput. When processing
quantized blocks, planar bit layouts prevent cross-byte shifts and allow vpmaddubsw to operate at
full vector width without integer saturation.

pub fn compute_q4_selected_rows(
    blocks: &[Q4Block],
    blocks_per_row: usize,
    rows: &[usize],
    out_vals: &mut [f32],
    qx: &[i8],
) {
    for (p, &row) in rows.iter().enumerate() {
        let off = row * blocks_per_row;
        out_vals[p] = dot_q4_row(&blocks[off..off + blocks_per_row], qx);
    }
}

A gestão escolar municipal organiza matrículas, turmas seriadas e multisseriadas, históricos de
avaliação e sincronização offline-first entre escolas com conectividade intermitente. Bancos
locais em SQLite combinados a logs determinísticos mantêm baixa latência em hardware modesto.

Modern database engines balance sequential scan throughput against random point lookups by pairing
compact in-memory indexes with cache-line-aligned pages. Prefetching the next selected block hides
DRAM latency whenever sparse row reads exceed 1 KiB per record.

SELECT s.id, s.full_name, e.grade_level, c.school_year
FROM students s
JOIN enrollments e ON e.student_id = s.id
JOIN classes c ON c.id = e.class_id
WHERE c.active = TRUE AND e.status = 'enrolled'
ORDER BY s.full_name ASC;
""" * 8


class VocabBinTokenizer:
    """Lê `vocab.bin` no formato exato de `parse_vocab_bin` em `rwkv7.rs`."""

    def __init__(self, vocab_bin_path: Path) -> None:
        raw = vocab_bin_path.read_bytes()
        (count,) = struct.unpack_from("<I", raw, 0)
        cursor = 4
        self.root: Dict[int, dict] = {}
        for idx in range(count):
            (tok_len,) = struct.unpack_from("<H", raw, cursor)
            cursor += 2
            bs = raw[cursor : cursor + tok_len]
            cursor += tok_len
            if tok_len == 0:
                continue
            node = self.root
            for b in bs:
                nxt = node.get(b)
                if nxt is None:
                    nxt = {}
                    node[b] = nxt
                node = nxt
            node[-1] = idx

    def encode(self, text: str) -> List[int]:
        data = text.encode("utf-8")
        out: List[int] = []
        n = len(data)
        i = 0
        while i < n:
            node = self.root
            best_idx = None
            best_end = i
            j = i
            while j < n:
                nxt = node.get(data[j])
                if nxt is None:
                    break
                node = nxt
                j += 1
                if -1 in node:
                    best_idx = node[-1]
                    best_end = j
            if best_idx is None:
                best_idx = 1 + data[i]
                best_end = i + 1
            out.append(best_idx)
            i = best_end
        return out


def read_matrix_f32(st: Dict[str, torch.Tensor], name: str) -> torch.Tensor:
    """Lê matriz `[out_dim, in_dim]` tanto em F32 quanto em par I8 (`.q` + `.scale`)."""
    q_name = f"{name}.q"
    s_name = f"{name}.scale"
    if q_name in st and s_name in st:
        return st[q_name].float() * st[s_name].float().unsqueeze(1)
    return st[name].float()


def lookup_emb_f32(st: Dict[str, torch.Tensor], tok_tensor: torch.Tensor) -> torch.Tensor:
    if "emb.weight.q" in st and "emb.weight.scale" in st:
        q = st["emb.weight.q"][tok_tensor].float()
        s = st["emb.weight.scale"][tok_tensor].float().unsqueeze(1)
        return q * s
    return st["emb.weight"][tok_tensor].float()


def load_calib_text(extra_file: Optional[Path]) -> str:
    parts = [MIXED_CALIB_CORPUS]
    if extra_file is not None and extra_file.exists():
        if extra_file.suffix == ".jsonl":
            with extra_file.open("r", encoding="utf-8", errors="ignore") as f:
                for idx, line in enumerate(f):
                    if idx >= 400:
                        break
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        if isinstance(obj, dict):
                            parts.append("\n".join(str(v) for v in obj.values() if isinstance(v, str)))
                        else:
                            parts.append(str(obj))
                    except json.JSONDecodeError:
                        parts.append(line)
        else:
            parts.append(extra_file.read_text(encoding="utf-8", errors="ignore")[:80_000])
    return "\n\n".join(parts)


@torch.no_grad()
def collect_x_cm_traces(
    st: Dict[str, torch.Tensor],
    cfg: dict,
    tokens: List[int],
) -> List[torch.Tensor]:
    """Forward fiel ao `rwkv7.rs` sobre `model.safetensors` coletando `x_cm` de cada camada."""
    n_layers = int(cfg["n_layers"])
    d_model = int(cfg["d_model"])
    head_dim = int(cfg["head_dim"])
    n_heads = d_model // head_dim
    ln_eps = float(cfg.get("layer_norm_eps", 1e-5))
    gn_eps = float(cfg.get("group_norm_eps", 64e-5))

    t_len = len(tokens)
    tok_tensor = torch.tensor(tokens, dtype=torch.long)

    x = lookup_emb_f32(st, tok_tensor)
    x = F.layer_norm(x, (d_model,), st["ln_in.weight"].float(), st["ln_in.bias"].float(), eps=ln_eps)

    traces: List[torch.Tensor] = []
    v_first: Optional[torch.Tensor] = None
    zeros_row = torch.zeros(1, d_model, dtype=torch.float32)

    for layer in range(n_layers):
        bp = f"blocks.{layer}"
        tm = f"{bp}.tm"
        cm = f"{bp}.cm"

        # --- Time-Mixing ---
        xx = F.layer_norm(x, (d_model,), st[f"{bp}.ln1.weight"].float(), st[f"{bp}.ln1.bias"].float(), eps=ln_eps)
        prev = torch.cat([zeros_row, xx[:-1]], dim=0)
        dx = prev - xx

        x_r = xx + dx * st[f"{tm}.x_r"].float().unsqueeze(0)
        x_w = xx + dx * st[f"{tm}.x_w"].float().unsqueeze(0)
        x_k = xx + dx * st[f"{tm}.x_k"].float().unsqueeze(0)
        x_v = xx + dx * st[f"{tm}.x_v"].float().unsqueeze(0)
        x_a = xx + dx * st[f"{tm}.x_a"].float().unsqueeze(0)
        x_g = xx + dx * st[f"{tm}.x_g"].float().unsqueeze(0)

        r = F.linear(x_r, read_matrix_f32(st, f"{tm}.receptance.weight"))
        k = F.linear(x_k, read_matrix_f32(st, f"{tm}.key.weight"))
        v = F.linear(x_v, read_matrix_f32(st, f"{tm}.value.weight"))

        w1_out = torch.tanh(F.linear(x_w, read_matrix_f32(st, f"{tm}.w1.weight")))
        w_logit = st[f"{tm}.w0"].float().unsqueeze(0) + F.linear(w1_out, read_matrix_f32(st, f"{tm}.w2.weight"))
        w_decay = torch.exp(NEG_EXP_NEG_HALF * torch.sigmoid(w_logit))

        a1_out = F.linear(x_a, read_matrix_f32(st, f"{tm}.a1.weight"))
        a = torch.sigmoid(st[f"{tm}.a0"].float().unsqueeze(0) + F.linear(a1_out, read_matrix_f32(st, f"{tm}.a2.weight")))

        g1_out = torch.sigmoid(F.linear(x_g, read_matrix_f32(st, f"{tm}.g1.weight")))
        g = F.linear(g1_out, read_matrix_f32(st, f"{tm}.g2.weight"))

        if layer == 0:
            v_first = v
        elif f"{tm}.v0" in st:
            v1_out = F.linear(x_v, read_matrix_f32(st, f"{tm}.v1.weight"))
            v_gate = torch.sigmoid(
                st[f"{tm}.v0"].float().unsqueeze(0) + F.linear(v1_out, read_matrix_f32(st, f"{tm}.v2.weight"))
            )
            v = v + (v_first - v) * v_gate

        kk = F.normalize(
            (k * st[f"{tm}.k_k"].float().unsqueeze(0)).view(t_len, n_heads, head_dim),
            dim=-1,
            p=2.0,
            eps=1e-12,
        )
        k_hat = (k * (1.0 + (a - 1.0) * st[f"{tm}.k_a"].float().unsqueeze(0))).view(t_len, n_heads, head_dim)
        r_h = r.view(t_len, n_heads, head_dim)
        v_h = v.view(t_len, n_heads, head_dim)
        w_h = w_decay.view(t_len, n_heads, head_dim)
        a_h = a.view(t_len, n_heads, head_dim)

        state = torch.zeros(n_heads, head_dim, head_dim, dtype=torch.float32)
        y_all = torch.empty(t_len, n_heads, head_dim, dtype=torch.float32)
        for t in range(t_len):
            kk_t = kk[t]
            ak_t = kk_t * a_h[t]
            sa = torch.bmm(state, kk_t.unsqueeze(-1)).squeeze(-1)
            state.mul_(w_h[t].unsqueeze(1))
            state.sub_(sa.unsqueeze(-1) * ak_t.unsqueeze(1))
            state.add_(v_h[t].unsqueeze(-1) * k_hat[t].unsqueeze(1))
            y_all[t] = torch.bmm(state, r_h[t].unsqueeze(-1)).squeeze(-1)

        y_gn = F.group_norm(
            y_all.reshape(t_len, d_model),
            num_groups=n_heads,
            weight=st[f"{tm}.ln_x.weight"].float(),
            bias=st[f"{tm}.ln_x.bias"].float(),
            eps=gn_eps,
        )
        r_k = st[f"{tm}.r_k"].float().view(1, n_heads, head_dim)
        bonus = ((r_h * k_hat * r_k).sum(dim=-1, keepdim=True) * v_h).reshape(t_len, d_model)
        tm_out = F.linear((y_gn + bonus) * g, read_matrix_f32(st, f"{tm}.output.weight"))
        x = x + tm_out

        # --- Channel-Mixing ---
        xx2 = F.layer_norm(x, (d_model,), st[f"{bp}.ln2.weight"].float(), st[f"{bp}.ln2.bias"].float(), eps=ln_eps)
        prev2 = torch.cat([zeros_row, xx2[:-1]], dim=0)
        x_cm = xx2 + (prev2 - xx2) * st[f"{cm}.x_k"].float().unsqueeze(0)
        traces.append(x_cm.clone())

        w_key = read_matrix_f32(st, f"{cm}.key.weight")
        w_val = read_matrix_f32(st, f"{cm}.value.weight")
        act = F.relu(F.linear(x_cm, w_key)).square_()
        x = x + F.linear(act, w_val)

    return traces


@torch.no_grad()
def compute_asvd_factors(
    w_key: torch.Tensor,
    x_cal: torch.Tensor,
    rank: int,
    oversample: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Retorna `(v_proj [rank, d_model], u_proj [ffn_dim, rank])` em `float32`."""
    x64 = x_cal.double()
    cx = (x64.T @ x64) / max(x64.shape[0], 1)
    cx = 0.5 * (cx + cx.T)

    evals, evecs = torch.linalg.eigh(cx)
    evals_pos = evals.clamp_min(0.0)
    ridge = max(1e-2 * float(evals_pos.mean().item()), 1e-5)
    evals_reg = evals_pos + ridge

    sqrt_lam = torch.sqrt(evals_reg)
    inv_sqrt_lam = 1.0 / sqrt_lam

    s_mat = (evecs * sqrt_lam.unsqueeze(0)).float()
    m = w_key.float() @ s_mat
    u_a, s_a, v_a = torch.svd_lowrank(m, q=rank + oversample, niter=4)

    rhs = (v_a[:, :rank] * s_a[:rank]).double()  # [d_model, rank]
    v_eff = (evecs @ (rhs * inv_sqrt_lam.unsqueeze(1))).float()  # [d_model, rank]

    v_proj = v_eff.T.contiguous()  # [rank, d_model]
    u_proj = u_a[:, :rank].contiguous()  # [ffn_dim, rank]
    return v_proj, u_proj


def main() -> None:
    parser = argparse.ArgumentParser(description="Anexa preditores ASVD r=64 ao modelo NeuroSym")
    parser.add_argument("--model-dir", type=Path, default=Path("artifacts/rwkv7_g1_15b"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/rwkv7_g1_15b_asvd"))
    parser.add_argument("--text-file", type=Path, default=Path("artifacts/verified_dataset.jsonl"))
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--top-k", type=int, default=2048, help="Linhas lidas por token (2048 = 25%% de 8192)")
    parser.add_argument("--calib-tokens", type=int, default=1024)
    parser.add_argument(
        "--skip-layers",
        type=int,
        nargs="*",
        default=[],
        help="Camadas mantidas densas (ex.: --skip-layers 0 para deixar L00 densa)",
    )
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    t0 = time.perf_counter()

    cfg_path = args.model_dir / "config.json"
    st_path = args.model_dir / "model.safetensors"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    vocab_path = args.model_dir / cfg.get("vocab_file", "vocab.bin")

    print(f"[1/4] Carregando {st_path} ...")
    st = load_file(str(st_path), device="cpu")
    n_layers = int(cfg["n_layers"])
    d_model = int(cfg["d_model"])
    ffn_dim = int(cfg["ffn_dim"])
    print(f"      L={n_layers} | d={d_model} | ffn={ffn_dim} | tensores={len(st)} ({time.perf_counter() - t0:.1f}s)")

    print(f"[2/4] Tokenizando corpus misto ({args.calib_tokens} tokens) com {vocab_path} ...")
    tok = VocabBinTokenizer(vocab_path)
    tokens = [int(cfg.get("bos_token_id", 0))] + tok.encode(load_calib_text(args.text_file))
    tokens = tokens[: args.calib_tokens]
    print(f"      Tokens de calibração prontos: {len(tokens)}")

    print("[3/4] Coletando traços reais de x_cm nas camadas...")
    t_fwd = time.perf_counter()
    traces = collect_x_cm_traces(st, cfg, tokens)
    print(f"      Traços coletados em {time.perf_counter() - t_fwd:.1f}s")

    skip_set: Set[int] = set(args.skip_layers)
    print(f"[4/4] Calculando ASVD (rank={args.rank}, top_k={args.top_k}, skip={sorted(skip_set)})...")
    t_svd = time.perf_counter()
    attached = 0
    for layer in range(n_layers):
        if layer in skip_set:
            continue
        w_key = read_matrix_f32(st, f"blocks.{layer}.cm.key.weight")
        v_proj, u_proj = compute_asvd_factors(w_key, traces[layer], rank=args.rank)
        st[f"blocks.{layer}.cm.key_asvd_v.weight"] = v_proj
        st[f"blocks.{layer}.cm.key_asvd_u.weight"] = u_proj
        attached += 1
    print(f"      {attached}/{n_layers} camadas fatoradas em {time.perf_counter() - t_svd:.1f}s")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if (args.out_dir / vocab_path.name) != vocab_path:
        shutil.copy2(vocab_path, args.out_dir / vocab_path.name)

    cfg["ffn_key_asvd_rank"] = args.rank
    cfg["ffn_key_asvd_top_k"] = args.top_k
    (args.out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    out_st = args.out_dir / "model.safetensors"
    save_file(st, str(out_st))
    print(f"[OK] Salvo em {args.out_dir} ({out_st.stat().st_size / (1024**2):.1f} MiB) | tempo total: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
