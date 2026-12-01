"""Measured sliding-window vs dense inference on our RTX 3070 Laptop GPU (PyTorch + CUDA).

A Gemma-3-1B-shaped decoder (26 layers, hidden 1152, 4 query / 1 KV heads, head_dim 256, FFN 6912, vocab 262144,
5 local : 1 global, window 512) with random BF16 weights: kernel timing does not depend on weight values, and no
gated checkpoint download is needed.

    python project2/measurements/gemma3_bench.py micro            # GEMM TFLOPS, copy bandwidth, per-kernel overhead in a CUDA graph
    python project2/measurements/gemma3_bench.py decode           # decode step time vs context and batch (CUDA graphs)
    python project2/measurements/gemma3_bench.py prefill          # prefill time vs prompt length
    python project2/measurements/gemma3_bench.py all

Attention implementations
- decode, global layer: two batched GEMMs + softmax over the whole cache of exactly ctx slots (all keys valid, no
  mask), see decode_attention(); not SDPA, whose kernel on this build does not split a one-token query over the
  keys. GQA handled by folding the query heads of a group into the query-length axis: q (B, kv, G, hd) vs k/v
  (B, kv, ctx, hd).
- decode, local layer: ring buffer of exactly w slots (Mistral-style rolling cache); with ctx >= w every slot is
  valid and attention is permutation-invariant over keys, so the whole ring is attended without a mask.
- prefill, global layer: SDPA with is_causal=True (K/V expanded to the query heads).
- prefill, local layer: blockwise local attention; queries in chunks of c tokens attend to the c + w - 1 keys that
  can fall in their windows, with a band mask; all chunks run in one batched SDPA call (cost linear in S).
Results are written to project2/results/bench3070_<kind>.csv; the decode run used for the
validation is kept as project2/measurements/rtx3070_decode.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DEV = "cuda"
DT = torch.bfloat16


@dataclass(frozen=True)
class Shape:
    layers: int = 26
    hidden: int = 1152
    heads: int = 4
    kv_heads: int = 1
    head_dim: int = 256
    ffn: int = 6912
    vocab: int = 262144
    window: int = 512
    local_per_global: int = 5

    @property
    def q_dim(self) -> int:
        return self.heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.kv_heads * self.head_dim

    def is_global(self, layer: int, mode: str) -> bool:
        if mode == "dense":
            return True
        return (layer + 1) % (self.local_per_global + 1) == 0


GEMMA3_1B = Shape()


# ----------------------------------------------------------------------------- timing helpers
def cuda_time_ms(fn, iters: int = 20, warmup: int = 5) -> Dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return {"median_ms": statistics.median(samples), "min_ms": min(samples), "max_ms": max(samples),
            "stdev_ms": statistics.pstdev(samples)}


def gpu_info() -> Dict[str, object]:
    props = torch.cuda.get_device_properties(0)
    return {"gpu": props.name, "sms": props.multi_processor_count, "mem_gib": props.total_memory / 2 ** 30,
            "torch": torch.__version__, "cuda": torch.version.cuda}


# ----------------------------------------------------------------------------- model pieces
class Weights:
    def __init__(self, shape: Shape, seed: int = 0):
        g = torch.Generator(device=DEV).manual_seed(seed)
        s = shape

        def rnd(*dims):
            return (torch.randn(*dims, device=DEV, dtype=DT, generator=g) * 0.02).contiguous()

        self.layers = []
        for _ in range(s.layers):
            self.layers.append({
                "ln1": torch.ones(s.hidden, device=DEV, dtype=DT),
                "ln2": torch.ones(s.hidden, device=DEV, dtype=DT),
                "ln3": torch.ones(s.hidden, device=DEV, dtype=DT),
                "ln4": torch.ones(s.hidden, device=DEV, dtype=DT),
                "qn": torch.ones(s.head_dim, device=DEV, dtype=DT),
                "kn": torch.ones(s.head_dim, device=DEV, dtype=DT),
                "wqkv": rnd(s.hidden, s.q_dim + 2 * s.kv_dim),
                "wo": rnd(s.q_dim, s.hidden),
                "wgu": rnd(s.hidden, 2 * s.ffn),
                "wd": rnd(s.ffn, s.hidden),
            })
        self.final_norm = torch.ones(s.hidden, device=DEV, dtype=DT)
        self.embed = rnd(s.vocab, s.hidden)  # tied LM head


def rms(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],), w, eps)


def mlp(x: torch.Tensor, lw: dict, shape: Shape) -> torch.Tensor:
    gu = x @ lw["wgu"]
    gate, up = gu.split(shape.ffn, dim=-1)
    return (F.gelu(gate, approximate="tanh") * up) @ lw["wd"]


def qkv_split(x: torch.Tensor, lw: dict, shape: Shape):
    b, t, _ = x.shape
    qkv = x @ lw["wqkv"]
    q, k, v = qkv.split([shape.q_dim, shape.kv_dim, shape.kv_dim], dim=-1)
    q = rms(q.view(b, t, shape.heads, shape.head_dim), lw["qn"]).transpose(1, 2)  # (B, H, T, hd)
    k = rms(k.view(b, t, shape.kv_heads, shape.head_dim), lw["kn"]).transpose(1, 2)  # (B, KV, T, hd)
    v = v.view(b, t, shape.kv_heads, shape.head_dim).transpose(1, 2)
    return q, k, v


# ----------------------------------------------------------------------------- decode
class DecodeState:
    """KV caches for one (batch, context) point. Local layers keep a ring of `window` slots."""

    def __init__(self, shape: Shape, batch: int, ctx: int, mode: str):
        self.shape, self.batch, self.ctx, self.mode = shape, batch, ctx, mode
        self.k, self.v = [], []
        for layer in range(shape.layers):
            slots = ctx if shape.is_global(layer, mode) else min(ctx, shape.window)
            self.k.append(torch.randn(batch, shape.kv_heads, slots, shape.head_dim, device=DEV, dtype=DT))
            self.v.append(torch.randn(batch, shape.kv_heads, slots, shape.head_dim, device=DEV, dtype=DT))
        self.write_pos = [(ctx - 1) % kk.shape[2] for kk in self.k]

    def kv_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.k + self.v)


def decode_attention(qg: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    """One-token attention as two batched GEMMs + softmax (the form RAPID-LLM models for decode).

    qg (B, KV, G, hd), k/v (B, KV, L, hd). cuBLAS parallelises over the key length L, unlike the SDPA
    'efficient' kernel, which assigns a whole short query to one thread block (no split-KV on this build)."""
    scores = torch.matmul(qg, k.transpose(-1, -2)) * scale  # (B, KV, G, L)
    probs = torch.softmax(scores.float(), dim=-1).to(v.dtype)
    return torch.matmul(probs, v)  # (B, KV, G, hd)


def decode_step(x: torch.Tensor, w: Weights, st: DecodeState) -> torch.Tensor:
    shape = st.shape
    b = x.shape[0]
    g = shape.heads // shape.kv_heads
    scale = shape.head_dim ** -0.5
    for layer, lw in enumerate(w.layers):
        h = rms(x, lw["ln1"])
        q, k, v = qkv_split(h, lw, shape)  # q (B, H, 1, hd)
        pos = st.write_pos[layer]
        st.k[layer][:, :, pos:pos + 1].copy_(k)
        st.v[layer][:, :, pos:pos + 1].copy_(v)
        qg = q.reshape(b, shape.kv_heads, g, shape.head_dim)  # fold the query heads of each group
        attn = decode_attention(qg, st.k[layer], st.v[layer], scale)  # (B, KV, G, hd)
        attn = attn.reshape(b, 1, shape.q_dim)
        x = x + rms(attn @ lw["wo"], lw["ln2"])
        x = x + rms(mlp(rms(x, lw["ln3"]), lw, shape), lw["ln4"])
    logits = rms(x, w.final_norm) @ w.embed.t()
    return logits


def bench_decode_point(w: Weights, shape: Shape, batch: int, ctx: int, mode: str, iters: int = 30) -> Dict[str, object]:
    st = DecodeState(shape, batch, ctx, mode)
    x = torch.randn(batch, 1, shape.hidden, device=DEV, dtype=DT)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):  # warm up allocations before capture
            decode_step(x, w, st)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        decode_step(x, w, st)
    t = cuda_time_ms(graph.replay, iters=iters, warmup=5)
    kv = st.kv_bytes()
    del graph, st
    torch.cuda.empty_cache()
    return {"mode": mode, "batch": batch, "ctx": ctx, "kv_bytes": kv, **t,
            "tok_s": batch / (t["median_ms"] * 1e-3)}


def kv_cache_bytes(shape: Shape, batch: int, ctx: int, mode: str) -> int:
    total = 0
    for layer in range(shape.layers):
        slots = ctx if shape.is_global(layer, mode) else min(ctx, shape.window)
        total += 2 * batch * shape.kv_heads * slots * shape.head_dim * 2
    return total


def fits_in_vram(extra_bytes: int, margin_bytes: int = 600 * 2 ** 20) -> bool:
    """Windows drivers silently spill CUDA allocations to system RAM when VRAM is full (sysmem fallback),
    which would time PCIe instead of GDDR6 - so points that would not fit are skipped explicitly."""
    torch.cuda.empty_cache()
    free, _total = torch.cuda.mem_get_info()
    return extra_bytes + margin_bytes < free


def _is_oom(exc: BaseException) -> bool:
    return isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()


def run_decode(args) -> List[Dict[str, object]]:
    shape = GEMMA3_1B
    w = Weights(shape)
    rows = []
    points = [(1, ctx) for ctx in (2048, 4096, 8192, 16384, 32768)]
    for ctx in (8192, 32768):
        points += [(b, ctx) for b in (2, 4, 8, 12, 16, 24, 32, 48, 64)]
    for mode in ("dense", "swa"):
        for batch, ctx in points:
            need = kv_cache_bytes(shape, batch, ctx, mode)
            if not fits_in_vram(need):
                print(f"[decode] {mode} B={batch} ctx={ctx}: skipped (KV {need / 2 ** 30:.2f} GiB does not fit)")
                rows.append({"mode": mode, "batch": batch, "ctx": ctx, "kv_bytes": need, "skipped": "vram"})
                continue
            try:
                row = bench_decode_point(w, shape, batch, ctx, mode)
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                if not _is_oom(exc):
                    raise
                torch.cuda.empty_cache()
                print(f"[decode] {mode} B={batch} ctx={ctx}: OOM")
                rows.append({"mode": mode, "batch": batch, "ctx": ctx, "kv_bytes": need, "skipped": "oom"})
                continue
            rows.append(row)
            print(f"[decode] {mode:5s} B={batch:3d} ctx={ctx:6d}  {row['median_ms']:8.3f} ms  "
                  f"{row['tok_s']:9.1f} tok/s  KV={row['kv_bytes'] / 2 ** 20:8.1f} MiB", flush=True)
    return rows


# ----------------------------------------------------------------------------- prefill
def local_attention_chunked(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, window: int, chunk: int) -> torch.Tensor:
    """Sliding-window causal attention (keys in [i - w + 1, i]) computed blockwise in one batched SDPA call.

    q: (B, H, S, hd); k, v: (B, H, S, hd) (already expanded to the query heads)."""
    b, h, s, hd = q.shape
    n_chunks = math.ceil(s / chunk)
    pad_q = n_chunks * chunk - s
    span = chunk + window - 1
    if pad_q:
        q = F.pad(q, (0, 0, 0, pad_q))
    kp = F.pad(k, (0, 0, window - 1, pad_q))  # (B, H, w - 1 + S + pad, hd)
    vp = F.pad(v, (0, 0, window - 1, pad_q))
    k_win = kp.unfold(2, span, chunk).permute(0, 2, 1, 4, 3)  # (B, n, H, span, hd)
    v_win = vp.unfold(2, span, chunk).permute(0, 2, 1, 4, 3)
    q_blk = q.view(b, h, n_chunks, chunk, hd).permute(0, 2, 1, 3, 4)  # (B, n, H, chunk, hd)
    # band mask: query r of chunk j (absolute i = j*c + r) sees padded keys at columns r .. r + w - 1
    rows = torch.arange(chunk, device=q.device).unsqueeze(1)
    cols = torch.arange(span, device=q.device).unsqueeze(0)
    band = (cols >= rows) & (cols <= rows + window - 1)
    first_valid = (torch.arange(n_chunks, device=q.device) * chunk).view(n_chunks, 1, 1) + cols.unsqueeze(0) >= window - 1
    mask = (band.unsqueeze(0) & first_valid).unsqueeze(1)  # (n, 1, chunk, span)
    out = F.scaled_dot_product_attention(
        q_blk.reshape(b * n_chunks, h, chunk, hd),
        k_win.reshape(b * n_chunks, h, span, hd),
        v_win.reshape(b * n_chunks, h, span, hd),
        attn_mask=mask.repeat(b, 1, 1, 1),
    )
    out = out.view(b, n_chunks, h, chunk, hd).permute(0, 2, 1, 3, 4).reshape(b, h, n_chunks * chunk, hd)
    return out[:, :, :s]


def prefill_forward(tokens_x: torch.Tensor, w: Weights, shape: Shape, mode: str, chunk: int) -> torch.Tensor:
    x = tokens_x
    b, s, _ = x.shape
    g = shape.heads // shape.kv_heads
    for layer, lw in enumerate(w.layers):
        h = rms(x, lw["ln1"])
        q, k, v = qkv_split(h, lw, shape)
        k = k.repeat_interleave(g, dim=1)
        v = v.repeat_interleave(g, dim=1)
        if shape.is_global(layer, mode) or s <= shape.window:
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            attn = local_attention_chunked(q, k, v, shape.window, chunk)
        attn = attn.transpose(1, 2).reshape(b, s, shape.q_dim)
        x = x + rms(attn @ lw["wo"], lw["ln2"])
        x = x + rms(mlp(rms(x, lw["ln3"]), lw, shape), lw["ln4"])
    return rms(x[:, -1:], w.final_norm) @ w.embed.t()  # logits for the last prompt token only


def run_prefill(args) -> List[Dict[str, object]]:
    shape = GEMMA3_1B
    w = Weights(shape)
    rows = []
    for mode in ("dense", "swa"):
        for s in (2048, 4096, 8192, 16384, 32768):
            # transient activations: ~ S x (2 * FFN + q/kv + expanded k/v) BF16, plus the band/chunk buffers
            need = s * (2 * shape.ffn + 4 * shape.q_dim + 2 * shape.hidden) * 2 * 2
            if not fits_in_vram(need):
                print(f"[prefill] {mode} S={s}: skipped (activations ~{need / 2 ** 30:.2f} GiB)")
                continue
            x = torch.randn(1, s, shape.hidden, device=DEV, dtype=DT)
            try:
                with torch.inference_mode():
                    t = cuda_time_ms(lambda: prefill_forward(x, w, shape, mode, args.chunk), iters=5, warmup=2)
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                if not _is_oom(exc):
                    raise
                torch.cuda.empty_cache()
                print(f"[prefill] {mode} S={s}: OOM")
                continue
            rows.append({"mode": mode, "batch": 1, "prompt": s, "chunk": args.chunk, **t})
            print(f"[prefill] {mode:5s} S={s:6d}  {t['median_ms']:9.2f} ms", flush=True)
            del x
            torch.cuda.empty_cache()
    return rows


# ----------------------------------------------------------------------------- micro-benchmarks (calibration)
def run_micro(args) -> List[Dict[str, object]]:
    rows = []
    for n in (4096, 8192):
        a = torch.randn(n, n, device=DEV, dtype=DT)
        b = torch.randn(n, n, device=DEV, dtype=DT)
        t = cuda_time_ms(lambda: a @ b, iters=20, warmup=5)
        rows.append({"bench": f"gemm_bf16_{n}", "median_ms": t["median_ms"],
                     "value": 2 * n ** 3 / (t["median_ms"] * 1e-3) / 1e12, "unit": "TFLOP/s"})
    x = torch.empty(1 << 30, device=DEV, dtype=torch.uint8)
    y = torch.empty_like(x)
    t = cuda_time_ms(lambda: y.copy_(x), iters=20, warmup=5)
    rows.append({"bench": "copy_1GiB", "median_ms": t["median_ms"],
                 "value": 2 * x.numel() / (t["median_ms"] * 1e-3) / 1e9, "unit": "GB/s (read+write)"})
    # weight-streaming GEMV like decode: (1 x 1152) @ (1152 x 13824) BF16
    a = torch.randn(1, 1152, device=DEV, dtype=DT)
    wmat = torch.randn(1152, 13824, device=DEV, dtype=DT)
    t = cuda_time_ms(lambda: a @ wmat, iters=50, warmup=10)
    rows.append({"bench": "gemv_1152x13824", "median_ms": t["median_ms"],
                 "value": wmat.numel() * 2 / (t["median_ms"] * 1e-3) / 1e9, "unit": "GB/s (weights)"})
    # decode-shaped weight streaming inside a CUDA graph: every projection GEMV of one Gemma-3-1B decode step
    # (no attention, no KV, no norms) -> effective weight bandwidth for batch 1
    shape = GEMMA3_1B
    wts = Weights(shape)
    xin = torch.randn(1, shape.hidden, device=DEV, dtype=DT)
    xffn = torch.randn(1, shape.ffn, device=DEV, dtype=DT)
    xq = torch.randn(1, shape.q_dim, device=DEV, dtype=DT)

    def weight_pass():
        for lw in wts.layers:
            xin @ lw["wqkv"]
            xq @ lw["wo"]
            xin @ lw["wgu"]
            xffn @ lw["wd"]
        xin @ wts.embed.t()

    weight_bytes = sum(sum(lw[k].numel() for k in ("wqkv", "wo", "wgu", "wd")) for lw in wts.layers) * 2
    weight_bytes += wts.embed.numel() * 2
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        weight_pass()
    torch.cuda.current_stream().wait_stream(stream)
    graph_w = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph_w):
        weight_pass()
    t = cuda_time_ms(graph_w.replay, iters=30, warmup=5)
    rows.append({"bench": "decode_weight_gemvs_graph", "median_ms": t["median_ms"],
                 "value": weight_bytes / (t["median_ms"] * 1e-3) / 1e9, "unit": "GB/s (weights, 105 GEMVs)",
                 "bytes": weight_bytes, "kernels": 4 * shape.layers + 1})
    del graph_w, wts
    torch.cuda.empty_cache()
    # attention kernels alone (calibrate RAPID's flash_util / flash_util_band for this GPU + kernel library)
    s_att, h_att, hd_att = 4096, shape.heads, shape.head_dim
    qa = torch.randn(1, h_att, s_att, hd_att, device=DEV, dtype=DT)
    ka, va = torch.randn_like(qa), torch.randn_like(qa)
    with torch.inference_mode():
        t = cuda_time_ms(lambda: F.scaled_dot_product_attention(qa, ka, va, is_causal=True), iters=30, warmup=5)
        rows.append({"bench": "attn_causal_s4096_h4_d256", "median_ms": t["median_ms"], "seq": s_att,
                     "heads": h_att, "head_dim": hd_att, "value": t["median_ms"], "unit": "ms"})
        t = cuda_time_ms(lambda: local_attention_chunked(qa, ka, va, shape.window, args.chunk), iters=30, warmup=5)
        rows.append({"bench": "attn_local_w512_s4096_h4_d256", "median_ms": t["median_ms"], "seq": s_att,
                     "heads": h_att, "head_dim": hd_att, "window": shape.window, "chunk": args.chunk,
                     "value": t["median_ms"], "unit": "ms"})
    del qa, ka, va
    torch.cuda.empty_cache()
    # per-kernel cost inside a CUDA graph (tiny element-wise kernels)
    z = torch.zeros(1024, device=DEV, dtype=torch.float32)
    n_kernels = 2000
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        z.add_(1.0)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(n_kernels):
            z.add_(1.0)
    t = cuda_time_ms(graph.replay, iters=20, warmup=5)
    rows.append({"bench": "graph_kernel_overhead", "median_ms": t["median_ms"],
                 "value": t["median_ms"] * 1e3 / n_kernels, "unit": "us per kernel"})
    for r in rows:
        print(f"[micro] {r['bench']:24s} {r['value']:10.2f} {r['unit']}  ({r['median_ms']:.3f} ms)")
    return rows


def write_csv(rows: List[Dict[str, object]], name: str) -> None:
    if not rows:
        return
    RESULTS.mkdir(parents=True, exist_ok=True)
    keys: List[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    path = RESULTS / f"bench3070_{name}.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["micro", "decode", "prefill", "all"])
    parser.add_argument("--chunk", type=int, default=256, help="query chunk for blockwise local attention")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    info = gpu_info()
    print(json.dumps(info))
    (RESULTS).mkdir(parents=True, exist_ok=True)
    (RESULTS / "bench3070_env.json").write_text(json.dumps({**info, "chunk": args.chunk,
                                                             "shape": asdict(GEMMA3_1B)}, indent=2))
    if args.what in ("micro", "all"):
        write_csv(run_micro(args), "micro")
    if args.what in ("decode", "all"):
        write_csv(run_decode(args), "decode")
    if args.what in ("prefill", "all"):
        write_csv(run_prefill(args), "prefill")


if __name__ == "__main__":
    main()
