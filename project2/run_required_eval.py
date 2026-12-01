"""Project 2, required evaluation.

Gemma 3 4B (w = 1024, 5 local : 1 global) on one A100 80 GB, batch 16, prompt 8192,
output 128 and 256, each compared with dense attention (the same model with every
layer global). Reports time per token, prefill time, peak memory and the largest
batch that fits.

    python project2/run_required_eval.py

Reads the four model configs in configs/model-config/project2/ and writes
project2/results/required_eval.{json,csv,md}.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from swa import A100, REPO, max_batch, run  # noqa: E402

CONFIG_DIR = REPO / "configs" / "model-config" / "project2"
RESULTS = Path(__file__).resolve().parent / "results"
OUTPUTS = (128, 256)
VARIANTS = (("dense", "dense (every layer global)"), ("swa", "sliding window (5 local : 1 global, w = 1024)"))


def load(variant: str, output: int):
    path = CONFIG_DIR / f"gemma_3_4b_{variant}_B16_S8192_O{output}.yaml"
    with open(path, "r", encoding="utf-8") as handle:
        return path, yaml.safe_load(handle)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = []
    for output in OUTPUTS:
        for variant, label in VARIANTS:
            path, model = load(variant, output)
            print(f"running {path.name} ...", flush=True)
            point = run(model, A100)
            limit = max_batch(model, A100)
            point.pop("decode_samples")
            rows.append({
                "variant": variant,
                "label": label,
                "model_config": str(path.relative_to(REPO)).replace("\\", "/"),
                "hardware_config": A100,
                **point,
                "max_batch": limit["max_batch"],
                "max_batch_peak_gib": limit["peak_gib"],
                "next_batch_peak_gib": limit["next_peak_gib"],
                "per_sequence_gib": limit["per_sequence_gib"],
                "fixed_gib": limit["fixed_gib"],
            })

    with open(RESULTS / "required_eval.json", "w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2)
    with open(RESULTS / "required_eval.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Project 2: required evaluation",
        "",
        "Gemma 3 4B on one A100 80 GB (`" + A100 + "`), batch 16, prompt 8192.",
        "Dense = the same model with every layer global. Ratio = sliding window / dense.",
        "",
    ]
    for output in OUTPUTS:
        dense = next(r for r in rows if r["variant"] == "dense" and r["output"] == output)
        swa = next(r for r in rows if r["variant"] == "swa" and r["output"] == output)

        def line(name, key, fmt, ratio=True):
            d, s = dense[key], swa[key]
            cell = f"| {name} | {fmt.format(d)} | {fmt.format(s)} | "
            return cell + (f"{s / d:.3f} |" if ratio else "- |")

        def fit(row):
            return "fits" if row["fits"] else f"over by {row['peak_gib'] - row['capacity_gib']:.2f} GiB"

        lines += [
            f"## Output {output} tokens",
            "",
            "| Metric | Dense | Sliding window | Ratio |",
            "|---|---|---|---|",
            line("Time per output token (ms)", "tpot_ms", "{:.3f}"),
            line("Prefill time (s)", "prefill_s", "{:.3f}"),
            line("Peak memory (GiB)", "peak_gib", "{:.2f}"),
            f"| Fits in 80 GiB at batch 16 | {fit(dense)} | {fit(swa)} | - |",
            line("Largest batch that fits", "max_batch", "{:d}"),
            line("Decode time, all output tokens (s)", "decode_s", "{:.3f}"),
            line("Time to first token (s)", "ttft_s", "{:.3f}"),
            line("Decode throughput (tokens/s, whole batch)", "tokens_per_s", "{:.1f}"),
            line("Peak memory during prefill (GiB)", "prefill_peak_gib", "{:.2f}"),
            line("Peak memory during decode (GiB)", "decode_peak_gib", "{:.2f}"),
            line("KV cache held at the end (GiB)", "kv_gib", "{:.2f}"),
            line("Memory per extra sequence near the limit (GiB)", "per_sequence_gib", "{:.3f}"),
            "",
        ]
    text = "\n".join(lines)
    (RESULTS / "required_eval.md").write_text(text, encoding="utf-8")
    print()
    print(text)


if __name__ == "__main__":
    main()
