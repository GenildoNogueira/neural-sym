#!/usr/bin/env python3
"""
Validação offline de preditores de baixo posto (SVD pura vs. ASVD) para `ffn.key`
no RWKV-7 g1 (`artifacts/raw/rwkv7-g1m-1.5b-20261130-ctx65536.pth`).

Avalia:
  1) Energia ReLU² capturada e recall de neurônios ativos por camada (r=64,128,256; k=15..30%).
  2) Impacto real end-to-end nos logits finais (Top-1, Top-5, KL, cosseno, Δ PPL).
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

NEG_EXP_NEG_HALF = -math.exp(-0.5)  # -0.6065306597126334

FALLBACK_CORPUS = """
A otimização de inferência de modelos recorrentes em CPU depende diretamente da largura de banda
de memória RAM e da taxa de acerto nas caches L1, L2 e L3. No RWKV-7, o estado recorrente tem
tamanho O(1) em relação ao comprimento do contexto, eliminando o crescimento linear do KV-Cache.
Na etapa de Channel-Mixing, a ativação ReLU ao quadrado produz alta esparsidade natural: mais de
85% das dimensões intermediárias zeram antes da multiplicação pela matriz ffn.value.

In Rust systems programming, keeping hot loops allocation-free with Box<[f32]> slices and explicit
AVX2/FMA intrinsics avoids heap churn and maximizes sustained memory throughput. When processing
quantized blocks, planar bit layouts prevent cross-byte shifts and allow vpmaddubsw to operate at
full vector width without integer saturation.

fn fused_channel_mixing(x: &[f32], key: &QuantMatrix, val: &QuantMatrix, out: &mut [f32]) {
    // 1. Preditor de baixo posto estima quais linhas da ffn.key ficarão positivas após ReLU².
    // 2. Apenas o subconjunto ativo de linhas de W_key é lido da DRAM e avaliado com precisão.
    // 3. Apenas as colunas correspondentes com ativação > 0 acumulam em out via ffn.value.
}

A estrutura educacional municipal exige organização rigorosa de matrículas, turmas seriadas e
multisseriadas, histórico escolar e sincronização offline-first entre escolas com conectividade
intermitente. Um banco SQLite local combinado a eventos determinísticos reduz conflitos e mantém
a latência de resposta constante mesmo em hardware modesto.
""" * 12


# ---------------------------------------------------------------------------
# Tokenizador RWKV World (compatível com rwkv_vocab_v20230424.txt)
# ---------------------------------------------------------------------------
class RwkvWorldTokenizer:
    def __init__(self, vocab_path: Path) -> None:
        self.root: Dict[int, dict] = {}
        self.token_bytes: Dict[int, bytes] = {}
        with vocab_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\r\n")
                if not line:
                    continue
                sp = line.index(" ")
                rp = line.rindex(" ")
                idx = int(line[:sp])
                raw = ast.literal_eval(line[sp + 1 : rp])
                bs = raw.encode("utf-8") if isinstance(raw, str) else bytes(raw)
                self.token_bytes[idx] = bs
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
                # Fallback seguro para byte bruto
                best_idx = data[i]
                best_end = i + 1
            out.append(best_idx)
            i = best_end
        return out


def load_text(path: Optional[Path]) -> str:
    if path is None or not path.exists():
        return FALLBACK_CORPUS
    if path.suffix == ".jsonl":
        chunks: List[str] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        parts = [str(v) for v in obj.values() if isinstance(v, str)]
                        chunks.append("\n".join(parts))
                    else:
                        chunks.append(str(obj))
                except json.JSONDecodeError:
                    chunks.append(line)
        text = "\n\n".join(chunks)
        return text if len(text) > 500 else (text + "\n" + FALLBACK_CORPUS)
    return path.read_text(encoding="utf-8", errors="ignore")


# ---------------------------------------------------------------------------
# Forward fiel do RWKV-7 g1 (camada por camada em bloco de T tokens)
# ---------------------------------------------------------------------------
def infer_rwkv7_dims(sd: Dict[str, torch.Tensor]) -> Tuple[int, int, int, int, int]:
    vocab_size, d_model = sd["emb.weight"].shape
    n_layers = 0
    while f"blocks.{n_layers}.ln1.weight" in sd:
        n_layers += 1
    r_k = sd["blocks.0.att.r_k"]
    n_heads, head_dim = r_k.shape
    ffn_dim = sd["blocks.0.ffn.key.weight"].shape[0]
    return n_layers, d_model, n_heads, head_dim, ffn_dim


@torch.no_grad()
def forward_rwkv7_sequence(
    sd: Dict[str, torch.Tensor],
    tokens: List[int],
    dims: Tuple[int, int, int, int, int],
    collect_x_cm: bool = False,
    predictors: Optional[List[Tuple[torch.Tensor, torch.Tensor, int]]] = None,
) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]], float]:
    """
    Executa o forward completo sobre `tokens` (`len = T`).
    - `collect_x_cm=True`: retorna lista com os tensores `x_cm` `[T, d_model]` de cada camada.
    - `predictors`: lista de `(U_r [ffn, r], V_r [d, r], top_k)` por camada para simular leitura esparsa de `ffn.key`.
    Retorna `(logits [T, V], x_cm_traces, sparsity_mean)`.
    """
    n_layers, d_model, n_heads, head_dim, _ = dims
    t_len = len(tokens)
    tok_tensor = torch.tensor(tokens, dtype=torch.long)

    x = sd["emb.weight"][tok_tensor].float()
    if "blocks.0.ln0.weight" in sd:
        x = F.layer_norm(
            x,
            (d_model,),
            weight=sd["blocks.0.ln0.weight"].float(),
            bias=sd["blocks.0.ln0.bias"].float(),
        )

    traces: Optional[List[torch.Tensor]] = [] if collect_x_cm else None
    v_first: Optional[torch.Tensor] = None
    total_ffn_elems = 0
    zero_ffn_elems = 0
    zeros_row = torch.zeros(1, d_model, dtype=torch.float32)

    for layer in range(n_layers):
        p = f"blocks.{layer}."
        att = p + "att."
        ffn = p + "ffn."

        # --- Time-Mixing ---
        xx = F.layer_norm(
            x,
            (d_model,),
            weight=sd[p + "ln1.weight"].float(),
            bias=sd[p + "ln1.bias"].float(),
        )
        prev = torch.cat([zeros_row, xx[:-1]], dim=0)
        dx = prev - xx

        x_r = xx + dx * sd[att + "x_r"].float().reshape(1, -1)
        x_w = xx + dx * sd[att + "x_w"].float().reshape(1, -1)
        x_k = xx + dx * sd[att + "x_k"].float().reshape(1, -1)
        x_v = xx + dx * sd[att + "x_v"].float().reshape(1, -1)
        x_a = xx + dx * sd[att + "x_a"].float().reshape(1, -1)
        x_g = xx + dx * sd[att + "x_g"].float().reshape(1, -1)

        r = F.linear(x_r, sd[att + "receptance.weight"].float())
        k = F.linear(x_k, sd[att + "key.weight"].float())
        v = F.linear(x_v, sd[att + "value.weight"].float())

        w_logit = (
            sd[att + "w0"].float().reshape(1, -1)
            + torch.tanh(x_w @ sd[att + "w1"].float()) @ sd[att + "w2"].float()
        )
        w_decay = torch.exp(NEG_EXP_NEG_HALF * torch.sigmoid(w_logit))

        a = torch.sigmoid(
            sd[att + "a0"].float().reshape(1, -1)
            + (x_a @ sd[att + "a1"].float()) @ sd[att + "a2"].float()
        )
        g = torch.sigmoid(x_g @ sd[att + "g1"].float()) @ sd[att + "g2"].float()

        if layer == 0:
            v_first = v
        elif (att + "v0") in sd:
            v_gate = torch.sigmoid(
                sd[att + "v0"].float().reshape(1, -1)
                + (x_v @ sd[att + "v1"].float()) @ sd[att + "v2"].float()
            )
            v = v + (v_first - v) * v_gate

        kk = F.normalize(
            (k * sd[att + "k_k"].float().reshape(1, -1)).view(t_len, n_heads, head_dim),
            dim=-1,
            p=2.0,
        )
        k_hat = (k * (1.0 + (a - 1.0) * sd[att + "k_a"].float().reshape(1, -1))).view(
            t_len, n_heads, head_dim
        )
        r_h = r.view(t_len, n_heads, head_dim)
        v_h = v.view(t_len, n_heads, head_dim)
        w_h = w_decay.view(t_len, n_heads, head_dim)
        a_h = a.view(t_len, n_heads, head_dim)

        # Recorrência WKV-7 por passo temporal (estado matricial [H, hd, hd])
        state = torch.zeros(n_heads, head_dim, head_dim, dtype=torch.float32)
        y_all = torch.empty(t_len, n_heads, head_dim, dtype=torch.float32)
        for t in range(t_len):
            kk_t = kk[t]  # [H, hd]
            ak_t = kk_t * a_h[t]  # [H, hd]
            # S_t = S_{t-1} * diag(w) - (S_{t-1} @ kk)(a * kk)^T + v @ k_hat^T
            sa = torch.bmm(state, kk_t.unsqueeze(-1)).squeeze(-1)  # [H, hd]
            state.mul_(w_h[t].unsqueeze(1))
            state.sub_(sa.unsqueeze(-1) * ak_t.unsqueeze(1))
            state.add_(v_h[t].unsqueeze(-1) * k_hat[t].unsqueeze(1))
            y_all[t] = torch.bmm(state, r_h[t].unsqueeze(-1)).squeeze(-1)

        y_flat = y_all.reshape(t_len, d_model)
        y_gn = F.group_norm(
            y_flat,
            num_groups=n_heads,
            weight=sd[att + "ln_x.weight"].float(),
            bias=sd[att + "ln_x.bias"].float(),
            eps=64e-5,
        )
        r_k = sd[att + "r_k"].float().view(1, n_heads, head_dim)
        bonus = ((r_h * k_hat * r_k).sum(dim=-1, keepdim=True) * v_h).reshape(t_len, d_model)
        tm_out = F.linear((y_gn + bonus) * g, sd[att + "output.weight"].float())
        x = x + tm_out

        # --- Channel-Mixing ---
        xx2 = F.layer_norm(
            x,
            (d_model,),
            weight=sd[p + "ln2.weight"].float(),
            bias=sd[p + "ln2.bias"].float(),
        )
        prev2 = torch.cat([zeros_row, xx2[:-1]], dim=0)
        x_cm = xx2 + (prev2 - xx2) * sd[ffn + "x_k"].float().reshape(1, -1)

        if traces is not None:
            traces.append(x_cm.clone())

        w_key = sd[ffn + "key.weight"].float()
        w_val = sd[ffn + "value.weight"].float()

        y_key = F.linear(x_cm, w_key)
        act = F.relu(y_key).square_()

        if predictors is not None:
            u_r, v_r, top_k = predictors[layer]
            # Simulação exata da leitura esparsa: avalia o preditor de baixo posto
            # e zera todas as linhas fora do top-k previsto antes de multiplicar por ffn.value.
            scores = (x_cm @ v_r) @ u_r.T
            top_idx = torch.topk(scores, k=top_k, dim=-1, sorted=False).indices
            mask = torch.zeros_like(act)
            mask.scatter_(1, top_idx, 1.0)
            act.mul_(mask)

        total_ffn_elems += act.numel()
        zero_ffn_elems += int((act == 0).sum().item())

        cm_out = F.linear(act, w_val)
        x = x + cm_out

    x = F.layer_norm(
        x,
        (d_model,),
        weight=sd["ln_out.weight"].float(),
        bias=sd["ln_out.bias"].float(),
    )
    logits = F.linear(x, sd["head.weight"].float())
    sparsity = zero_ffn_elems / max(total_ffn_elems, 1)
    return logits, traces, sparsity


# ---------------------------------------------------------------------------
# Construção dos fatores SVD pura e ASVD (Cholesky + svd_lowrank)
# ---------------------------------------------------------------------------
@torch.no_grad()
def build_layer_factors(
    sd: Dict[str, torch.Tensor],
    calib_traces: List[torch.Tensor],
    max_rank: int,
    oversample: int = 32,
) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], List[Tuple[torch.Tensor, torch.Tensor]]]:
    """
    Calcula uma única fatoração de posto `max_rank` por camada para:
      - SVD pura: W_key ≈ U @ V^T
      - ASVD: minimiza E[|| (W_key - U @ V^T) x_cm ||_2^2] via `eigh` em float64 (estável mesmo com N_cal < d).
    Retorna pares `(U [ffn, max_rank], V [d, max_rank])` fatiáveis para r = 64, 128, 256.
    """
    svd_factors: List[Tuple[torch.Tensor, torch.Tensor]] = []
    asvd_factors: List[Tuple[torch.Tensor, torch.Tensor]] = []
    n_layers = len(calib_traces)
    q = max_rank + oversample

    for layer in range(n_layers):
        w = sd[f"blocks.{layer}.ffn.key.weight"].float()  # [ffn, d]

        # 1) SVD pura
        u_s, s_s, v_s = torch.svd_lowrank(w, q=q, niter=4)
        svd_factors.append(
            (u_s[:, :max_rank].contiguous(), (v_s[:, :max_rank] * s_s[:max_rank]).contiguous())
        )

        # 2) ASVD via autodecomposição simétrica em float64 (nunca falha em posto incompleto)
        x_cal = calib_traces[layer].double()  # [N_cal, d]
        cx = (x_cal.T @ x_cal) / max(x_cal.shape[0], 1)
        cx = 0.5 * (cx + cx.T)

        evals, evecs = torch.linalg.eigh(cx)
        evals_pos = evals.clamp_min(0.0)
        # Shrinkage suave evita amplificar ruído nas direções não vistas quando N_cal < d
        ridge = max(1e-2 * float(evals_pos.mean().item()), 1e-5)
        evals_reg = evals_pos + ridge

        sqrt_lam = torch.sqrt(evals_reg)
        inv_sqrt_lam = 1.0 / sqrt_lam

        # S = Q @ diag(sqrt_lam)  =>  S @ S^T = C_x + ridge * I
        s_mat = (evecs * sqrt_lam.unsqueeze(0)).float()
        m = w @ s_mat  # [ffn, d]
        u_a, s_a, v_a = torch.svd_lowrank(m, q=q, niter=4)

        # V_eff = Q @ diag(1 / sqrt_lam) @ (V_a * S_a)
        rhs = (v_a[:, :max_rank] * s_a[:max_rank]).double()
        v_eff = (evecs @ (rhs * inv_sqrt_lam.unsqueeze(1))).float()
        asvd_factors.append((u_a[:, :max_rank].contiguous(), v_eff.contiguous()))

    return svd_factors, asvd_factors


# ---------------------------------------------------------------------------
# Métricas offline de traços e end-to-end de logits
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_traces_offline(
    sd: Dict[str, torch.Tensor],
    eval_traces: List[torch.Tensor],
    factors: List[Tuple[torch.Tensor, torch.Tensor]],
    ranks: List[int],
    k_fracs: List[float],
) -> Dict[Tuple[int, float], Dict[str, float]]:
    n_layers = len(eval_traces)
    ffn_dim = sd["blocks.0.ffn.key.weight"].shape[0]

    # Pré-calcula ativação verdadeira ReLU² uma vez por camada
    acc: Dict[Tuple[int, float], Dict[str, object]] = {
        (r, kf): {"energy_num": 0.0, "energy_den": 0.0, "rec_num": 0, "rec_den": 0, "layer_energy": []}
        for r in ranks
        for kf in k_fracs
    }

    for layer in range(n_layers):
        x_ev = eval_traces[layer].float()
        w_key = sd[f"blocks.{layer}.ffn.key.weight"].float()
        y_true = F.linear(x_ev, w_key)
        relu2 = F.relu(y_true).square()
        active_mask = relu2 > 0
        tot_energy = float(relu2.sum().item())
        tot_active = int(active_mask.sum().item())

        u_full, v_full = factors[layer]
        for r in ranks:
            scores = (x_ev @ v_full[:, :r]) @ u_full[:, :r].T
            for kf in k_fracs:
                top_k = max(1, int(round(kf * ffn_dim)))
                top_idx = torch.topk(scores, k=top_k, dim=-1, sorted=False).indices
                cap_energy = float(relu2.gather(1, top_idx).sum().item())
                cap_active = int(active_mask.gather(1, top_idx).sum().item())

                st = acc[(r, kf)]
                st["energy_num"] = float(st["energy_num"]) + cap_energy
                st["energy_den"] = float(st["energy_den"]) + tot_energy
                st["rec_num"] = int(st["rec_num"]) + cap_active
                st["rec_den"] = int(st["rec_den"]) + tot_active
                st["layer_energy"].append(100.0 * cap_energy / max(tot_energy, 1e-12))

    summary: Dict[Tuple[int, float], Dict[str, float]] = {}
    for key, st in acc.items():
        le = st["layer_energy"]
        min_e = min(le)
        worst_l = le.index(min_e)
        summary[key] = {
            "energy_pct": 100.0 * float(st["energy_num"]) / max(float(st["energy_den"]), 1e-12),
            "recall_pct": 100.0 * int(st["rec_num"]) / max(int(st["rec_den"]), 1),
            "worst_layer_energy_pct": min_e,
            "worst_layer_idx": float(worst_l),
        }
    return summary


@torch.no_grad()
def compare_logits_e2e(
    logits_ref: torch.Tensor,
    logits_approx: torch.Tensor,
    eval_tokens: List[int],
) -> Dict[str, float]:
    """Compara logits `[T, V]` do modelo exato vs. modelo com `ffn.key` podado pelo preditor."""
    ref = logits_ref.double()
    app = logits_approx.double()

    top1_ref = ref.argmax(dim=-1)
    top1_app = app.argmax(dim=-1)
    top1_match = float((top1_ref == top1_app).float().mean().item()) * 100.0

    top5_app = torch.topk(app, k=5, dim=-1).indices
    top5_match = float((top5_app == top1_ref.unsqueeze(-1)).any(dim=-1).float().mean().item()) * 100.0

    log_p = F.log_softmax(ref, dim=-1)
    log_q = F.log_softmax(app, dim=-1)
    p = log_p.exp()
    kl_per_tok = (p * (log_p - log_q)).sum(dim=-1).clamp_min(0.0)
    kl_mean = float(kl_per_tok.mean().item())
    kl_max = float(kl_per_tok.max().item())

    cos = float(F.cosine_similarity(ref, app, dim=-1).mean().item())

    # Perplexidade teacher-forced (next-token NLL em eval_tokens[1:])
    targets = torch.tensor(eval_tokens[1:], dtype=torch.long)
    nll_ref = float(F.nll_loss(log_p[:-1], targets).item())
    nll_app = float(F.nll_loss(log_q[:-1], targets).item())
    ppl_ref = math.exp(min(nll_ref, 20.0))
    ppl_app = math.exp(min(nll_app, 20.0))

    return {
        "top1_pct": top1_match,
        "top5_pct": top5_match,
        "kl_mean": kl_mean,
        "kl_max": kl_max,
        "cosine": cos,
        "ppl_ref": ppl_ref,
        "ppl_app": ppl_app,
        "delta_ppl": ppl_app - ppl_ref,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Avalia SVD vs ASVD na ffn.key do RWKV-7 1.5B")
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=Path("artifacts/raw/rwkv7-g1m-1.5b-20261130-ctx65536.pth"),
    )
    parser.add_argument(
        "--vocab",
        type=Path,
        default=Path("artifacts/pretrained/rwkv_vocab_v20230424.txt"),
    )
    parser.add_argument(
        "--text-file",
        type=Path,
        default=Path("artifacts/verified_dataset.jsonl"),
        help="Arquivo .txt ou .jsonl para gerar tokens reais (fallback embutido se ausente)",
    )
    parser.add_argument("--calib-tokens", type=int, default=384)
    parser.add_argument("--eval-tokens", type=int, default=128)
    parser.add_argument("--ranks", type=int, nargs="+", default=[64, 128, 256])
    parser.add_argument("--k-fracs", type=float, nargs="+", default=[0.15, 0.20, 0.25, 0.30])
    parser.add_argument("--e2e-k", type=float, default=0.20, help="Fração de linhas no teste E2E de logits")
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    t0 = time.perf_counter()

    print(f"[1/5] Carregando checkpoint: {args.ckpt}")
    sd = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    dims = infer_rwkv7_dims(sd)
    n_layers, d_model, n_heads, head_dim, ffn_dim = dims
    print(
        f"      Perfil: L={n_layers} | d={d_model} | H={n_heads}x{head_dim} | ffn={ffn_dim} "
        f"| carregado em {time.perf_counter() - t0:.1f}s"
    )

    print(f"[2/5] Tokenizando corpus ({args.text_file}) com {args.vocab}")
    tok = RwkvWorldTokenizer(args.vocab)
    text = load_text(args.text_file)
    all_tokens = tok.encode(text)
    needed = args.calib_tokens + args.eval_tokens
    while len(all_tokens) < needed:
        all_tokens.extend(tok.encode(FALLBACK_CORPUS))
    calib_toks = all_tokens[: args.calib_tokens]
    eval_toks = all_tokens[args.calib_tokens : needed]
    print(f"      Calibração: {len(calib_toks)} tokens | Avaliação (disjunta): {len(eval_toks)} tokens")

    print("[3/5] Coletando traços reais de x_cm (calibração + avaliação baseline)...")
    t_fwd = time.perf_counter()
    _, calib_traces, sp_cal = forward_rwkv7_sequence(sd, calib_toks, dims, collect_x_cm=True)
    logits_ref, eval_traces, sp_eval = forward_rwkv7_sequence(sd, eval_toks, dims, collect_x_cm=True)
    assert calib_traces is not None and eval_traces is not None
    print(
        f"      Esparsidade ReLU² real: calib={sp_cal * 100:.1f}% | eval={sp_eval * 100:.1f}% "
        f"| tempo={time.perf_counter() - t_fwd:.1f}s"
    )

    max_rank = max(args.ranks)
    print(f"[4/5] Fatorando W_key nas {n_layers} camadas (SVD pura + ASVD até posto {max_rank})...")
    t_svd = time.perf_counter()
    svd_factors, asvd_factors = build_layer_factors(sd, calib_traces, max_rank=max_rank)
    print(f"      Fatorações concluídas em {time.perf_counter() - t_svd:.1f}s")

    # Tabela 1: Energia ReLU² capturada e Recall por camada (offline nos traços de avaliação)
    print("\n================ [A] TRAÇOS OFFLINE (24 camadas, tokens de avaliação) ================")
    print(
        f"{'Método':<8} | {'Posto':>5} | {'Bytes pred':>10} | {'k lido':>6} | "
        f"{'Energia ReLU²':>13} | {'Recall ativa':>12} | {'Pior camada':>16}"
    )
    print("-" * 86)
    for method_name, factors in [("SVD", svd_factors), ("ASVD", asvd_factors)]:
        res = evaluate_traces_offline(sd, eval_traces, factors, args.ranks, args.k_fracs)
        for r in args.ranks:
            pred_pct = 100.0 * r * (ffn_dim + d_model) / (ffn_dim * d_model)
            for kf in args.k_fracs:
                m = res[(r, kf)]
                print(
                    f"{method_name:<8} | {r:>5} | {pred_pct:>9.1f}% | {kf * 100:>5.0f}% | "
                    f"{m['energy_pct']:>12.2f}% | {m['recall_pct']:>11.2f}% | "
                    f"L{int(m['worst_layer_idx']):02d} ({m['worst_layer_energy_pct']:5.1f}%)"
                )
        print("-" * 86)

    # Tabela 2: Forward completo E2E com ffn.key podado em todas as 24 camadas
    top_k_e2e = max(1, int(round(args.e2e_k * ffn_dim)))
    print(
        f"\n[5/5] Rodando avaliação END-TO-END (24 camadas podadas, k={args.e2e_k * 100:.0f}% = {top_k_e2e}/{ffn_dim} linhas)..."
    )
    print(
        f"\n================ [B] LOGITS END-TO-END (k={args.e2e_k * 100:.0f}%, {len(eval_toks)} tokens) ================"
    )
    print(
        f"{'Método':<8} | {'Posto':>5} | {'Tráfego key':>11} | {'Top-1':>7} | {'Top-5':>7} | "
        f"{'KL médio':>9} | {'KL máx':>8} | {'Cosseno':>8} | {'PPL (ref->apr)':>16}"
    )
    print("-" * 102)
    for method_name, factors in [("SVD", svd_factors), ("ASVD", asvd_factors)]:
        for r in args.ranks:
            pred_list = [(u[:, :r], v[:, :r], top_k_e2e) for (u, v) in factors]
            logits_app, _, _ = forward_rwkv7_sequence(
                sd, eval_toks, dims, collect_x_cm=False, predictors=pred_list
            )
            m = compare_logits_e2e(logits_ref, logits_app, eval_toks)
            pred_ratio = r * (ffn_dim + d_model) / (ffn_dim * d_model)
            tot_key_pct = (pred_ratio + args.e2e_k) * 100.0
            print(
                f"{method_name:<8} | {r:>5} | {tot_key_pct:>10.1f}% | "
                f"{m['top1_pct']:>6.1f}% | {m['top5_pct']:>6.1f}% | "
                f"{m['kl_mean']:>9.5f} | {m['kl_max']:>8.4f} | {m['cosine']:>8.5f} | "
                f"{m['ppl_ref']:6.2f} -> {m['ppl_app']:6.2f}"
            )
    print("=" * 102)
    print(f"Tempo total: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
