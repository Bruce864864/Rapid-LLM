"""Project 2 check against a real GPU: decode-step time, dense and sliding window.

Measurements (project2/measurements/rtx3070_decode.csv) were taken on our RTX 3070
Laptop GPU with project2/measurements/gemma3_bench.py: a Gemma-3-1B-shaped decoder
(26 layers, hidden 1152, 4 query / 1 KV heads of 256, feed-forward 6912, 5 local : 1
global, w = 512) with random bf16 weights, one decode step inside a CUDA graph, across
context lengths and batch sizes. Local layers keep a ring buffer of exactly w tokens.

RAPID-LLM prices the same step on configs/hardware-config/project2/rtx3070_laptop.yaml,
a hardware file fitted to three micro-benchmarks only (see its header), so no decode
measurement enters the model.

    python project2/validate_3070.py     # writes project2/results/validation_3070.csv
"""

from __future__ import annotations

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from swa import DENSE, model_dict, run, window  # noqa: E402

HERE = Path(__file__).resolve().parent
MEASURED = HERE / "measurements" / "rtx3070_decode.csv"
RESULTS = HERE / "results"
RTX3070 = "configs/hardware-config/project2/rtx3070_laptop.yaml"
GEMMA_3_1B_SHAPE = {
    "model_id": "gemma_3_1b_shape", "hidden_dim": 1152, "num_layers": 26, "intermediate_size": 6912,
    "vocab_size": 262144,
    "attention": {"num_heads": 4, "kv_heads": 1, "head_dim": 256},
    "moe": {"moe_intermediate_size": 6912, "first_k_dense_replace": 26},
}
WINDOWS = {"dense": DENSE, "swa": window(512, 6)}


def predict(point) -> float:
    """Model time in ms of one decode step at `context` tokens (the first decode step
    after a prompt of context - 1 tokens)."""
    mode, batch, context = point
    model = model_dict(batch=batch, prompt=context - 1, output=2, window=WINDOWS[mode],
                       model_param=GEMMA_3_1B_SHAPE, project_param={"prefill_logits": "last"})
    step, step_context, seconds = run(model, RTX3070)["decode_samples"][0]
    assert (step, step_context) == (0, context)
    return 1e3 * seconds


def main() -> None:
    points, measured = [], []
    with open(MEASURED, "r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["median_ms"]:
                points.append((row["mode"], int(row["batch"]), int(row["ctx"])))
                measured.append(float(row["median_ms"]))
    with ProcessPoolExecutor(max_workers=6) as pool:
        modeled = list(pool.map(predict, points))
    rows = [
        {"mode": mode, "batch": batch, "context": context, "measured_ms": meas, "model_ms": model,
         "error_pct": 100.0 * (model - meas) / meas}
        for (mode, batch, context), meas, model in zip(points, measured, modeled)
    ]
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "validation_3070.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    def mean_abs(selected):
        return sum(abs(row["error_pct"]) for row in selected) / len(selected)

    by_key = {(row["mode"], row["batch"], row["context"]): row for row in rows}
    print(f"{len(rows)} measured decode points")
    for mode in ("dense", "swa"):
        selected = [row for row in rows if row["mode"] == mode]
        worst = max(selected, key=lambda row: abs(row["error_pct"]))
        print(f"  {mode:5s}: mean |error| {mean_abs(selected):.1f}%, worst {worst['error_pct']:+.1f}% "
              f"(batch {worst['batch']}, context {worst['context']})")
    print("  time saved by the window (dense - sliding window), measured vs model:")
    for (mode, batch, context), dense in sorted(by_key.items(), key=lambda item: (item[0][2], item[0][1])):
        if mode != "dense" or ("swa", batch, context) not in by_key:
            continue
        local = by_key[("swa", batch, context)]
        saved_measured = dense["measured_ms"] - local["measured_ms"]
        saved_model = dense["model_ms"] - local["model_ms"]
        print(f"    batch {batch:2d}, context {context:5d}: {saved_measured:6.3f} ms vs {saved_model:6.3f} ms")


if __name__ == "__main__":
    main()
