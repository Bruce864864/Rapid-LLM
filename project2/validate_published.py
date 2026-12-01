"""Project 2 checks against published numbers (project2/measurements/published_points.csv).

    python project2/validate_published.py     # writes results/validation_published.csv, flash_fit.json

1. Preliminary course handout, "What does SWA save?": KV cache per request at a prompt
   of 128K (17.0 and 2.61 GiB) and the batch that fits in about 65 GiB of KV (3 and 24).
2. Gemma 3 technical report (suggested reading). Table 3: memory with and without the KV
   cache at a context of 32,768, for the 4B, 12B and 27B models. Section 5.2 / Fig. 5: KV
   cache of the local/global mix against global only (a 2B ablation model, so only the
   ratio of the two can be compared, not the share of the weights).
   Mistral 7B (suggested reading): the rolling buffer cache (8x less cache at 32K with
   W = 4096) and the attention speedup of the window (2x at 16K with W = 4096).
3. FlashMask (arXiv 2410.01359), A100: time of the attention kernel alone, causal and
   sliding window, at 8K / 32K / 128K tokens. RAPID-LLM prices FlashAttention tiles at a
   fixed 25% utilization; this compares that with the measurement, fits the utilization
   on the 32K pair only, and checks the fit on the 8K and 128K pairs it has not seen.
4. Mixture of Attention Spans (MoA, arXiv 2406.14909), Table 5: dense decode throughput of
   Vicuna-7B under vLLM on an A100 80 GB at its largest batch.
5. MiniMax Sparse Attention paper (arXiv 2606.13392): attention-only speedups at a
   context of one million tokens, for the stretch case study.

The last part re-runs prefill with the fitted utilization (project_param, off by
default) to show how much of the prefill gain depends on that one assumption.
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from case_studies import GEMMA_3_12B, GEMMA_3_27B  # noqa: E402
from swa import A100, DENSE, GIB, _parse, decode_only, model_dict, peak_memory, run, window  # noqa: E402

import llm_util  # noqa: E402  (the import of swa puts the repository root on sys.path)
from inference_timing import TimeCalculationLLMInference  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
POINTS = HERE / "measurements" / "published_points.csv"

HANDOUT = "preliminary course handout, 'What does SWA save?'"
FLASHMASK_SHAPE = {  # hidden 4096 = 32 heads x 128, the shape of the FlashMask kernel benchmark
    "hidden_dim": 4096, "num_layers": 2, "intermediate_size": 11008, "vocab_size": 32000,
    "attention": {"attention_type": "mha", "num_heads": 32, "kv_heads": 32, "head_dim": 128},
    "moe": {"moe_intermediate_size": 11008, "first_k_dense_replace": 2},
}
MISTRAL_7B = {  # Mistral 7B paper, Table 1
    "model_id": "mistral_7b", "tied_embeddings": False, "hidden_dim": 4096, "num_layers": 32,
    "intermediate_size": 14336, "vocab_size": 32000,
    "attention": {"num_heads": 32, "kv_heads": 8, "head_dim": 128},
    "moe": {"moe_intermediate_size": 14336, "first_k_dense_replace": 32},
}
VICUNA_7B = {  # Llama-2-7B shape
    "model_id": "vicuna_7b", "tied_embeddings": False, "hidden_dim": 4096, "num_layers": 32,
    "intermediate_size": 11008, "vocab_size": 32000,
    "attention": {"attention_type": "mha", "num_heads": 32, "kv_heads": 32, "head_dim": 128},
    "moe": {"moe_intermediate_size": 11008, "first_k_dense_replace": 32},
}


def published():
    with open(POINTS, "r", encoding="utf-8", newline="") as handle:
        return {(row["dataset"], row["id"]): row for row in csv.DictReader(handle)}


def timing_object(model, workdir):
    hw_config, model_config = _parse(model, A100, workdir)
    return TimeCalculationLLMInference(hw_config, model_config, "LLM", output_dir=workdir)


def kv_gib_per_request(timing, context: int) -> float:
    token_layer_bytes = llm_util.attention_kv_cache_token_bytes(
        timing.attention_type, batch_size=1, kv_heads=timing.kv_heads, head_dim=timing.head_dim,
        precision_bytes=timing.precision.kv_cache)
    return token_layer_bytes * sum(timing.kv_cache_tokens_by_layer(context)) / GIB


def row(check, quantity, unit, model, reference, source, note=""):
    error = "" if reference in (None, "") else 100.0 * (model - float(reference)) / float(reference)
    return {"check": check, "quantity": quantity, "unit": unit, "model": model, "reference": reference,
            "error_pct": error, "note": note, "source": source}


def memory_checks(points, workdir):
    rows = []
    timings = {
        "dense": timing_object(model_dict(batch=1, prompt=8, output=2, window=DENSE), workdir),
        "5:1": timing_object(model_dict(batch=1, prompt=8, output=2, window=window(1024, 6)), workdir),
    }
    context = 128 * 1024
    for name, label, reference in (("dense", "dense", 17.0), ("5:1", "sliding window 5:1, w = 1024", 2.61)):
        kv = kv_gib_per_request(timings[name], context)
        rows.append(row("handout", f"KV cache per request at 128K, {label}", "GiB", kv, reference, HANDOUT))
        rows.append(row("handout", f"Batch that fits in 65 GiB of KV at 128K, {label}", "sequences",
                        int(65.0 // kv), 3 if name == "dense" else 24, HANDOUT))
    # Gemma 3 report, Table 3: memory at a context of 32,768 with and without the KV cache.
    # Its KV column is a full-length cache on every layer; the window is not counted there.
    table = "V1c_gemma3_table3"
    context = 32768
    gb = GIB / 1e9  # the report uses decimal GB
    weights = peak_memory(model_dict(batch=1, prompt=1, output=1, window=DENSE))["decode_peak_gib"]
    kv_ref, weights_ref = points[(table, "kv_32k_4b")], points[(table, "weights_4b")]
    dense_4b = kv_gib_per_request(timings["dense"], context)
    rows.append(row("gemma3_report", "KV cache at 32K, Gemma 3 4B, every layer full length", "GB", dense_4b * gb,
                    float(kv_ref["value"]), kv_ref["source"], "report Table 3: 12.7 - 8.0 GB"))
    rows.append(row("gemma3_report", "KV cache / weights at 32K, Gemma 3 4B, every layer full length", "%",
                    100 * dense_4b / weights, 100 * float(kv_ref["value"]) / float(weights_ref["value"]),
                    kv_ref["source"], f"ours: weights {weights * gb:.2f} GB (text backbone, bf16); report: 4.7 / 8.0"))
    rows.append(row("gemma3_report", "KV cache at 32K, Gemma 3 4B, sliding window 5:1, w = 1024", "GB",
                    kv_gib_per_request(timings["5:1"], context) * gb, None, kv_ref["source"],
                    "what Table 3 would show if it counted the window; it reports 4.7 GB"))
    for name, shape in (("12b", GEMMA_3_12B), ("27b", GEMMA_3_27B)):
        timing = timing_object(model_dict(batch=1, prompt=8, output=2, window=DENSE, model_param=shape), workdir)
        reference = points[(table, f"kv_32k_{name}")]
        rows.append(row("gemma3_report", f"KV cache at 32K, Gemma 3 {name.upper()}, every layer full length", "GB",
                        kv_gib_per_request(timing, context) * gb, float(reference["value"]), reference["source"],
                        "report Table 3; it does not say what else its +KV column holds"))
    # Gemma 3 report, Fig. 5: a 2B ablation model, so the share of the weights is not
    # comparable with the 4B model. The mix over global only is: it depends on the layer
    # pattern alone. The report does not give the depth of that model; 26 layers assumed.
    top, bound = (points[("V1b_gemma3_report", key)] for key in
                  ("kv_over_weights_global_only_32k", "kv_over_weights_hybrid_32k"))
    layers = {"num_layers": 26, "moe": {"first_k_dense_replace": 26}}
    mixed = timing_object(model_dict(batch=1, prompt=8, output=2, window=window(1024, 4), model_param=layers), workdir)
    rows.append(row("gemma3_report", "KV cache of 1 global in 4 layers, w = 1024, over global only at 32K (26 layers)",
                    "ratio", sum(mixed.kv_cache_tokens_by_layer(context)) / (26.0 * context),
                    float(bound["value"]) / float(top["value"]), bound["source"],
                    "report Fig. 5 text: less than 15% against 60%, so the reference is an upper bound"))
    return rows


def mistral_checks(points, workdir, fitted):
    """Mistral 7B (suggested reading): what its sliding window saves in cache and in attention
    time. `fitted` is the FlashAttention utilization fitted on FlashMask (flash_checks)."""
    rows = []
    cache, speed = points[("V7_mistral7b", "cache_reduction_32k")], points[("V7_mistral7b", "attention_speedup_16k")]
    timings = {name: timing_object(model_dict(batch=1, prompt=8, output=2, window=block, model_param=MISTRAL_7B), workdir)
               for name, block in (("dense", DENSE), ("window", window(4096, 1000)))}
    rows.append(row("mistral_7b", "Rolling buffer cache at 32K tokens, W = 4096: cache reduction", "x",
                    kv_gib_per_request(timings["dense"], 32768) / kv_gib_per_request(timings["window"], 32768),
                    float(cache["value"]), cache["source"], "every layer local, as in Mistral 7B"))
    timing = timings["dense"]
    sms = timing.hw_config.tech_config.core.num_bundles
    for label, params in (("25% utilization", {}), ("fitted utilization", fitted)):
        timing.project_param = dict(params)
        full = timing.flash_attention_kernel_forward(1, 4096, 16384, 32, 8, sms)[0]
        band = timing.flash_attention_kernel_forward(1, 4096, 16384, 32, 8, sms, attention_window=4096)[0]
        rows.append(row("mistral_7b", f"Attention speedup of the window at 16K tokens, W = 4096, {label}", "x",
                        full / band, float(speed["value"]), speed["source"],
                        "attention kernel only; the paper compares with a vanilla attention baseline"))
    timing.project_param = {}
    return rows


def flash_checks(points, workdir):
    timing = timing_object(model_dict(batch=1, prompt=1024, output=2, window=DENSE, model_param=FLASHMASK_SHAPE),
                           workdir)
    sms = timing.hw_config.tech_config.core.num_bundles
    cases = {  # tokens -> batch (128K tokens per call), window (inferred from the reported sparsity: N / 16)
        8192: (16, 512, "8k"), 32768: (4, 2048, "32k"), 131072: (1, 8192, "128k"),
    }

    def kernel_ms(tokens, banded, utilization=None, band_utilization=None):
        batch, band, _ = cases[tokens]
        timing.project_param = {} if utilization is None else {
            "flash_utilization": utilization, "flash_utilization_band": band_utilization or utilization}
        return 1e3 * timing.flash_attention_kernel_forward(
            batch, 4096, tokens, 32, 32, sms, attention_window=band if banded else None)[0]

    def fit(banded, target_ms):  # kernel time falls as utilization rises
        low, high = 0.02, 1.0
        for _ in range(60):
            middle = 0.5 * (low + high)
            if kernel_ms(32768, banded, middle, middle) > target_ms:
                low = middle
            else:
                high = middle
        return 0.5 * (low + high)

    def measured(tokens, banded):
        return points[("V2_flashmask", ("sw_" if banded else "causal_") + cases[tokens][2])]

    fitted = {"flash_utilization": fit(False, float(measured(32768, False)["value"])),
              "flash_utilization_band": fit(True, float(measured(32768, True)["value"]))}
    rows = []
    for tokens in cases:
        for banded, label in ((False, "causal"), (True, f"sliding window (w = {cases[tokens][1]})")):
            point = measured(tokens, banded)
            reference = float(point["value"])
            rows.append(row("flashmask", f"Attention kernel, {tokens // 1024}K tokens, {label}, 25% utilization",
                            "ms", kernel_ms(tokens, banded), reference, point["source"],
                            "RAPID-LLM as shipped"))
            rows.append(row("flashmask", f"Attention kernel, {tokens // 1024}K tokens, {label}, fitted utilization",
                            "ms", kernel_ms(tokens, banded, fitted["flash_utilization"],
                                            fitted["flash_utilization_band"]), reference, point["source"],
                            "fitted on this point" if tokens == 32768 else "not used in the fit"))
        ratio_ref = float(measured(tokens, True)["value"]) / float(measured(tokens, False)["value"])
        rows.append(row("flashmask", f"Sliding window / causal kernel time, {tokens // 1024}K tokens, tile count only",
                        "ratio", kernel_ms(tokens, True) / kernel_ms(tokens, False), ratio_ref,
                        measured(tokens, True)["source"], "window not stated in the paper; inferred as N / 16"))
    timing.project_param = {}
    return rows, fitted


def decode_checks(points):
    rows = []
    for context, tag in ((4096, "4k"), (8192, "8k"), (16384, "16k")):
        batch = int(float(points[("V3_moa_dense", f"maxbatch_{tag}")]["value"]))
        reference = points[("V3_moa_dense", f"throughput_{tag}")]
        model = decode_only(model_dict(batch=batch, prompt=context, output=256, window=DENSE, model_param=VICUNA_7B))
        rows.append(row("moa_vicuna", f"Vicuna-7B dense decode throughput, {context // 1024}K context, batch {batch}",
                        "tokens/s", model["tokens_per_s"], float(reference["value"]), reference["source"],
                        "vLLM on an A100 80 GB"))
    return rows


MSA_PAPER_SHAPE = {  # attention of the MSA paper's model: 64 query heads, 4 KV heads, head width 128
    "hidden_dim": 8192, "num_layers": 2, "intermediate_size": 8192, "vocab_size": 32000,
    "attention": {"attention_type": "gqa", "num_heads": 64, "kv_heads": 4, "head_dim": 128},
    "moe": {"moe_intermediate_size": 8192, "first_k_dense_replace": 2},
}


def msa_checks(points, workdir):
    """Attention-only speedups at a context of one million tokens, as the MSA paper reports them."""
    context = 1_000_000
    msa_param = {"msa": {"block_size": 128, "top_k": 16, "index_dim": 128, "layers": "all"}}
    timing = timing_object(model_dict(batch=1, prompt=1024, output=2, window=DENSE, model_param=MSA_PAPER_SHAPE,
                                      project_param=msa_param), workdir)
    config = timing._msa_config()

    def decode_attention(tokens):
        ops, _ = timing._build_decode_transformer_results(batch_size=1, total_seq_len=tokens, use_moe_layer=False)
        return ops["attention"].total_forward_time()

    decode_speedup = decode_attention(context) / (
        decode_attention(config["budget"]) + timing._msa_decode_index_time(config, 1, context))
    sms = timing.hw_config.tech_config.core.num_bundles
    dense_prefill = timing.flash_attention_kernel_forward(1, 8192, context, 64, 4, sms)[0]
    msa_prefill = timing.flash_attention_kernel_forward(1, 8192, context, 64, 4, sms,
                                                        attention_window=config["budget"])[0]
    prefill_speedup = dense_prefill / (msa_prefill + timing._msa_prefill_index_time(config, 1, context))
    decode_ref = points[("V6_msa_paper", "decode_speedup_1m")]
    prefill_ref = points[("V6_msa_paper", "prefill_speedup_1m")]
    flops_ref = points[("V6_msa_paper", "flops_reduction_1m")]
    note = "attention only, 1M tokens, block 128, top-k 16; the paper measured on H800 GPUs"
    return [
        row("msa_paper", "MSA decode attention speedup at 1M tokens", "x", decode_speedup,
            float(decode_ref["value"]), decode_ref["source"], note),
        row("msa_paper", "MSA prefill attention speedup at 1M tokens (paper: measured time)", "x", prefill_speedup,
            float(prefill_ref["value"]), prefill_ref["source"], note),
        row("msa_paper", "MSA prefill attention speedup at 1M tokens (paper: FLOPs reduction)", "x", prefill_speedup,
            float(flops_ref["value"]), flops_ref["source"], note),
    ]


def _prefill_point(task):
    batch, prompt, variant, project_param = task
    model = model_dict(batch=batch, prompt=prompt, output=128,
                       window=DENSE if variant == "dense" else window(1024, 6), project_param=project_param)
    return batch, prompt, variant, bool(project_param), run(model)["prefill_s"]


def prefill_with_fitted_utilization(fitted):
    """Prefill at the required point and at long prompts, as shipped and with the fitted
    FlashAttention utilization."""
    tasks = [(batch, prompt, variant, params)
             for batch, prompt in ((16, 8192), (1, 32768), (1, 131072))
             for params in (None, fitted) for variant in ("dense", "swa")]
    with ProcessPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_prefill_point, tasks))
    table = {(batch, prompt, variant, calibrated): seconds for batch, prompt, variant, calibrated, seconds in results}
    rows = []
    for batch, prompt in ((16, 8192), (1, 32768), (1, 131072)):
        for calibrated, label in ((False, "25% utilization"), (True, "fitted utilization")):
            dense, local = table[(batch, prompt, "dense", calibrated)], table[(batch, prompt, "swa", calibrated)]
            rows.append({"batch": batch, "prompt": prompt, "utilization": label, "prefill_dense_s": dense,
                         "prefill_swa_s": local, "ratio": local / dense})
    return rows


def main() -> None:
    points = published()
    RESULTS.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="swa_pub_") as workdir, contextlib.redirect_stdout(io.StringIO()):
        rows = memory_checks(points, workdir)
        flash_rows, fitted = flash_checks(points, workdir)
        rows += mistral_checks(points, workdir, fitted) + flash_rows + decode_checks(points) + msa_checks(points, workdir)
    with open(RESULTS / "validation_published.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (RESULTS / "flash_fit.json").write_text(json.dumps(fitted, indent=2), encoding="utf-8")
    for item in rows:
        error = "" if item["error_pct"] == "" else f"{item['error_pct']:+.1f}%"
        reference = "" if item["reference"] in (None, "") else f"{float(item['reference']):.4g}"
        print(f"{item['quantity'][:78]:78s} {item['model']:10.4g} {reference:>8s} {error:>8s}")
    print("fitted FlashAttention utilization:", {key: round(value, 4) for key, value in fitted.items()})

    prefill = prefill_with_fitted_utilization(fitted)
    with open(RESULTS / "prefill_fitted_utilization.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(prefill[0].keys()))
        writer.writeheader()
        writer.writerows(prefill)
    for item in prefill:
        print(f"batch {item['batch']:2d} prompt {item['prompt']:6d} {item['utilization']:19s} "
              f"dense {item['prefill_dense_s']:7.3f} s, sliding window {item['prefill_swa_s']:7.3f} s, "
              f"ratio {item['ratio']:.3f}")


if __name__ == "__main__":
    main()
