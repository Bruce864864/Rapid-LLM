"""Project 2 case studies: where sliding-window attention helps, where it stops, and why.

    python project2/case_studies.py all            # every study (about 55 minutes on 8 processes)
    python project2/case_studies.py prompt window  # only the named ones

Each study writes one CSV to project2/results/. Unless a study says otherwise the model
is Gemma 3 4B from configs/model-config/course_project/ on the course A100 80 GB config,
output 128 tokens, and every setting goes through the model config.

  prompt    prompt length 256 .. 131072: the window only matters once the prompt is longer
  window    window size x local:global pattern at the required point
  memory    what fills the 80 GiB, and the largest batch, with the output head on every
            prompt token (RAPID-LLM's prefill) or on the last one (project_param)
  batch     decode throughput against batch size
  hardware  A100 against the course H100 config
  models    Gemma 3 12B / 27B and Llama-3.1-8B with the same window
  breakdown attention against everything else in a decode step and in prefill
  common    dense and sliding window at batch 14, the largest batch at which both fit
  grid      the preliminary handout's sweep: prompt 8K / 32K / 128K x window 512 / 1K / 4K
            x pattern 1:1 / 5:1 / all local, batch up to the largest that fits
  design    one hardware resource changed at a time (project2/make_hardware.py)
  msa       stretch: MiniMax Sparse Attention alone and on the global layers of the window model
  chunk     prefill in chunks (project_param.prefill_chunk, Mistral 7B's "pre-fill and
            chunking"): what then limits the batch, and what the chunk size costs
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_hardware import VARIANTS as HARDWARE_VARIANTS, path_of  # noqa: E402
from swa import A100, DENSE, GEMMA_3_4B, H100, decode_only, max_batch, model_dict, run, window  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
OUTPUT = 128
LAST = {"prefill_logits": "last"}  # project_param: output head on the last prompt token only
CHUNK = 1024  # prefill chunk of the chunk study: the window size, as Mistral 7B suggests
LLAMA_8B = "configs/model-config/course_project/Llama3.1-8B_inf.yaml"

# Gemma 3 12B and 27B text backbones: text_config of the Hugging Face gemma-3-12b-it and
# gemma-3-27b-it config.json (read from the public unsloth mirrors, 2026-11-14). Same
# vocabulary (262208), window (1024) and pattern (6) as the 4B model.
GEMMA_3_12B = {
    "model_id": "gemma_3_12b", "hidden_dim": 3840, "num_layers": 48, "intermediate_size": 15360,
    "attention": {"num_heads": 16, "kv_heads": 8, "head_dim": 256},
    "moe": {"moe_intermediate_size": 15360, "first_k_dense_replace": 48},
}
GEMMA_3_27B = {
    "model_id": "gemma_3_27b", "hidden_dim": 5376, "num_layers": 62, "intermediate_size": 21504,
    "attention": {"num_heads": 32, "kv_heads": 16, "head_dim": 128},
    "moe": {"moe_intermediate_size": 21504, "first_k_dense_replace": 62},
}

VARIANTS = (("dense", DENSE), ("swa", window(1024, 6)))


def job(tags: Dict[str, Any], model: Dict[str, Any], hardware: str = A100, *, timing: bool = True,
        limit: bool = False, limits: tuple = ()) -> Dict[str, Any]:
    """One row of a study. timing: a full run. limit: the largest batch under RAPID-LLM's
    own memory model (columns max_batch, per_sequence_gib, ...). limits: further batch
    limits by name, written as max_batch_<name>:
      "stock"  RAPID-LLM's prefill (output head on every prompt token)
      "last"   output head on the last prompt token only
      "chunk"  as "last", and the prompt is prefilled in chunks of CHUNK tokens
      "decode" the decode phase alone: weights, KV cache and one token of activations
    """
    return {"tags": tags, "model": model, "hardware": hardware, "timing": timing, "limit": limit,
            "limits": tuple(limits)}


def limit_model(model: Dict[str, Any], kind: str) -> Dict[str, Any]:
    if kind in ("last", "chunk"):
        model = copy.deepcopy(model)
        project_param = model.setdefault("project_param", {})
        project_param["prefill_logits"] = "last"
        if kind == "chunk":
            project_param["prefill_chunk"] = CHUNK
    return model


def _group_key(item: Dict[str, Any]) -> str:
    """Jobs with the same prefill shapes share one process, so the simulator prices the
    non-attention GEMMs once for all of them (window variants, output lengths)."""
    params = json.loads(json.dumps(item["model"]["model_param"]))
    prompt = params.pop("seq_len") - params["decode_len"]
    params.pop("decode_len")
    params["attention"].pop("window", None)
    return json.dumps([item["hardware"], prompt, params, item["model"].get("project_param")], sort_keys=True)


def _timing_task(group: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for index, item in group:
        result = run(item["model"], item["hardware"])
        result.pop("decode_samples")
        out.append((index, result))
    return out


def _limit_task(indexed: Any) -> List[Any]:
    index, item, kind = indexed
    if kind is None:
        found = max_batch(item["model"], item["hardware"])
        return [(index, {
            "max_batch": found["max_batch"],
            "max_batch_peak_gib": found["peak_gib"],
            "per_sequence_gib": found["per_sequence_gib"],
            "fixed_gib": found["fixed_gib"],
            "capacity_gib": found["capacity_gib"],
        })]
    found = max_batch(limit_model(item["model"], kind), item["hardware"],
                      phase="decode" if kind == "decode" else "peak")
    return [(index, {f"max_batch_{kind}": found["max_batch"], f"per_sequence_gib_{kind}": found["per_sequence_gib"]})]


def _task(task: Any) -> List[Any]:
    kind, payload = task
    return _timing_task(payload) if kind == "timing" else _limit_task(payload)


def collect(name: str, jobs: List[Dict[str, Any]], workers: int) -> List[Dict[str, Any]]:
    # Timing runs are grouped by prefill shape (see _group_key); every largest-batch
    # search is a task of its own, since it uses memory estimates only.
    groups: Dict[str, List[Any]] = {}
    tasks: List[Any] = []
    for index, item in enumerate(jobs):
        if item["timing"]:
            groups.setdefault(_group_key(item), []).append((index, item))
        if item["limit"]:
            tasks.append(("limit", (index, item, None)))
        for kind in item["limits"]:
            tasks.append(("limit", (index, item, kind)))

    def cost(group):  # largest prefill first
        params = group[0][1]["model"]["model_param"]
        return -params["global_batch_size"] * params["seq_len"] * len(group)

    tasks = [("timing", group) for group in sorted(groups.values(), key=cost)] + tasks
    started = time.time()
    rows: List[Dict[str, Any]] = [dict(item["tags"]) for item in jobs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for done, part in enumerate(pool.map(_task, tasks), 1):
            for index, values in part:
                rows[index].update(values)
            if done % 5 == 0 or done == len(tasks):
                print(f"[{name}] {done}/{len(tasks)} tasks, {time.time() - started:.0f}s", flush=True)
    return rows


def write(name: str, rows: List[Dict[str, Any]]) -> None:
    fields: List[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / f"cs_{name}.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[{name}] wrote {len(rows)} rows to project2/results/cs_{name}.csv", flush=True)


def execute(name: str, jobs: List[Dict[str, Any]], workers: int) -> List[Dict[str, Any]]:
    rows = collect(name, jobs, workers)
    write(name, rows)
    return rows


def with_batch(model: Dict[str, Any], batch: int) -> Dict[str, Any]:
    model = copy.deepcopy(model)
    model["model_param"]["global_batch_size"] = int(batch)
    return model


def study_prompt() -> List[Dict[str, Any]]:
    jobs = []
    for batch, prompts in ((1, [256 << i for i in range(10)]), (16, [256 << i for i in range(6)])):
        for prompt in prompts:
            for variant, block in VARIANTS:
                jobs.append(job(
                    {"study": "prompt", "variant": variant},
                    model_dict(batch=batch, prompt=prompt, output=OUTPUT, window=block),
                    limit=(batch == 1),
                ))
    return jobs


def study_window() -> List[Dict[str, Any]]:
    batch, prompt = 16, 8192
    jobs = [job({"study": "window", "variant": "dense", "window_size": 0, "interval": 1, "pattern": "dense"},
                model_dict(batch=batch, prompt=prompt, output=OUTPUT, window=DENSE), limit=True)]
    patterns = ((2, "1:1"), (3, "2:1"), (6, "5:1"), (12, "11:1"), (1000, "all local"))
    for interval, pattern in patterns:
        for window_size in (128, 256, 512, 1024, 2048, 4096, 8192):
            jobs.append(job(
                {"study": "window", "variant": "swa", "window_size": window_size, "interval": interval,
                 "pattern": pattern},
                model_dict(batch=batch, prompt=prompt, output=OUTPUT, window=window(window_size, interval)),
                limit=True,
            ))
    return jobs


def study_memory() -> List[Dict[str, Any]]:
    jobs = []
    for prompt in (2048, 8192, 32768, 131072):
        for logits, project_param in (("all", None), ("last", LAST)):
            for variant, block in VARIANTS:
                jobs.append(job(
                    {"study": "memory", "variant": variant, "prefill_logits": logits, "prompt": prompt},
                    model_dict(batch=1, prompt=prompt, output=OUTPUT, window=block, project_param=project_param),
                    timing=False, limit=True,
                ))
    return jobs


def study_batch() -> List[Dict[str, Any]]:
    # Decode does not depend on the prefill output head, so the cheaper "last" prefill is
    # priced here; the memory study gives the batch limits under both assumptions.
    jobs = []
    # 14 / 17 and 51 / 117 are the largest batches that fit (dense / sliding window) with the
    # output head on every prompt token and on the last one; see the memory study.
    for batch in (1, 2, 4, 8, 12, 14, 16, 17, 24, 32, 48, 51, 64, 96, 117, 128):
        for variant, block in VARIANTS:
            jobs.append(job(
                {"study": "batch", "variant": variant, "prefill_logits": "last"},
                model_dict(batch=batch, prompt=8192, output=OUTPUT, window=block, project_param=LAST),
            ))
    return jobs


def study_hardware() -> List[Dict[str, Any]]:
    jobs = []
    for name, hardware in (("A100 80GB", A100), ("H100 SXM5 80GB", H100)):
        for batch, prompt in ((16, 8192), (1, 131072)):
            for variant, block in VARIANTS:
                jobs.append(job(
                    {"study": "hardware", "hardware": name, "variant": variant},
                    model_dict(batch=batch, prompt=prompt, output=OUTPUT, window=block),
                    hardware, limit=True,
                ))
    return jobs


def study_models() -> List[Dict[str, Any]]:
    jobs = []
    shapes = (
        ("Gemma 3 4B", GEMMA_3_4B, None),
        ("Gemma 3 12B", GEMMA_3_4B, GEMMA_3_12B),
        ("Gemma 3 27B", GEMMA_3_4B, GEMMA_3_27B),
        ("Llama-3.1-8B + window", LLAMA_8B, None),
    )
    for name, base, overrides in shapes:
        for batch, prompt in ((4, 8192), (1, 32768)):
            for variant, block in VARIANTS:
                jobs.append(job(
                    {"study": "models", "model": name, "variant": variant},
                    model_dict(base, batch=batch, prompt=prompt, output=OUTPUT, window=block, model_param=overrides),
                    limit=True,
                ))
    return jobs


MSA = {"msa": {"block_size": 128, "top_k": 16, "index_dim": 128, "layers": "global"}}  # budget 2048 tokens


def study_msa() -> List[Dict[str, Any]]:
    # Stretch of the preliminary handout: MiniMax Sparse Attention cuts reads, not memory.
    # "msa": every layer of the dense model uses it. "swa+msa": the 5 global layers do.
    cases = (("dense", DENSE, None), ("swa", window(1024, 6), None),
             ("msa", DENSE, MSA), ("swa+msa", window(1024, 6), MSA))
    return [job({"study": "msa", "variant": variant},
                model_dict(batch=batch, prompt=prompt, output=OUTPUT, window=block, project_param=project_param),
                limits=("stock", "decode"))
            for batch, prompt in ((16, 8192), (1, 32768), (1, 131072))
            for variant, block, project_param in cases]


def study_common() -> List[Dict[str, Any]]:
    # Dense does not fit at the required batch of 16. Batch 14 is the largest batch at
    # which both fit, so its times describe two runs that could both happen.
    return [job({"study": "common", "variant": variant},
                model_dict(batch=14, prompt=8192, output=output, window=block))
            for output in (128, 256) for variant, block in VARIANTS]


def decode_fields(model: Dict[str, Any], hardware: str, limits: Dict[str, Any]) -> Dict[str, Any]:
    """Decode behaviour against batch size, from decode-only runs.

    One decode step costs fixed_ms + per_sequence_ms x batch: the weights are read once,
    each sequence adds its own KV read. Throughput batch / step therefore climbs towards
    a ceiling of 1 / per_sequence_ms and is at half of it at batch fixed_ms / per_sequence_ms.
    The line is extrapolated from batch 1 and 2, so the ceiling is its asymptote, not a measured
    limit; without a positive slope there is no ceiling (NaN).
    """
    one, two = decode_only(with_batch(model, 1), hardware), decode_only(with_batch(model, 2), hardware)
    per_sequence = two["tpot_ms"] - one["tpot_ms"]
    fixed = one["tpot_ms"] - per_sequence
    sloped = per_sequence > 0
    out = {
        "tpot_ms_batch1": one["tpot_ms"],
        "step_fixed_ms": fixed,
        "step_per_sequence_ms": per_sequence,
        "ceiling_tokens_per_s": 1e3 / per_sequence if sloped else float("nan"),
        "half_ceiling_batch": fixed / per_sequence if sloped else float("nan"),
    }
    for kind, batch in limits.items():
        if batch and batch > 0:
            out[f"tokens_per_s_{kind}"] = decode_only(with_batch(model, int(batch)), hardware)["tokens_per_s"]
    return out


GRID_PROMPTS = (8192, 32768, 131072)
GRID_VARIANTS = [("dense", 0, 1, "dense", DENSE)] + [
    ("swa", window_size, interval, pattern, window(window_size, interval))
    for interval, pattern in ((2, "1:1"), (6, "5:1"), (1000, "all local"))
    for window_size in (512, 1024, 4096)
]


def grid(workers: int) -> None:
    """The sweep of the preliminary handout: prompt 8K / 32K / 128K, output 128, window
    512 / 1K / 4K, local:global 1:1 / 5:1 / all local, batch up to the largest that fits.

    cs_grid.csv has one row per configuration: prefill time and step time at batch 1,
    the largest batch under three memory assumptions, tokens/s at each, and where more
    batch stops raising tokens/s. cs_grid_batch.csv has tokens/s against batch.
    """
    jobs = []
    for prompt in GRID_PROMPTS:
        for variant, window_size, interval, pattern, block in GRID_VARIANTS:
            jobs.append(job(
                {"study": "grid", "variant": variant, "window_size": window_size, "interval": interval,
                 "pattern": pattern},
                model_dict(batch=1, prompt=prompt, output=OUTPUT, window=block),
                limits=("stock", "last", "decode"),
            ))
    rows = collect("grid", jobs, workers)
    curve = []
    for row, item in zip(rows, jobs):
        limits = {kind: row[f"max_batch_{kind}"] for kind in ("stock", "last", "decode")}
        row.update(decode_fields(item["model"], item["hardware"], limits))
        row["kv_gib_per_sequence"] = row["kv_gib"]
        batches = sorted({1 << k for k in range(13) if (1 << k) <= max(1, limits["decode"])}
                         | {int(b) for b in limits.values() if b and b > 0})
        for batch in batches:
            point = decode_only(with_batch(item["model"], batch), item["hardware"])
            curve.append({**item["tags"], "prompt": row["prompt"], "batch": batch, "tpot_ms": point["tpot_ms"],
                          "tokens_per_s": point["tokens_per_s"]})
    write("grid", rows)
    write("grid_batch", curve)


def design(workers: int) -> None:
    """Hardware-design case study: one A100 resource changed at a time (memory size,
    memory bandwidth, compute rate), required point otherwise. Which resource does a
    sliding-window model still need, and which one does it stop needing?"""
    hardware = [("A100 80GB", "baseline", 1.0, A100)]
    for name, (_pattern, _line, _what) in HARDWARE_VARIANTS.items():
        kind = "memory" if "_mem" in name else "bandwidth" if "_bw" in name else "compute"
        text = name.split("_", 1)[1]
        factor = (float(text[3:-2]) / 80.0 if kind == "memory"
                  else float(text[2 if kind == "bandwidth" else 7:-1].replace("p", ".")))
        hardware.append((name, kind, factor, path_of(name)))
    jobs = []
    for name, kind, factor, path in hardware:
        for variant, block in VARIANTS:
            jobs.append(job(
                {"study": "design", "hardware": name, "resource": kind, "factor": factor, "variant": variant},
                model_dict(batch=16, prompt=8192, output=OUTPUT, window=block),
                path, timing=(kind != "memory"), limits=("stock", "last", "decode"),
            ))
    rows = collect("design", jobs, workers)
    baseline = {row["variant"]: row for row in rows if row["resource"] == "baseline"}
    for row, item in zip(rows, jobs):
        if row["resource"] == "memory":  # memory size changes no time: reuse the baseline run
            for key in ("prefill_s", "tpot_ms", "tokens_per_s", "ttft_s"):
                row[key] = baseline[row["variant"]][key]
        limits = {kind: row[f"max_batch_{kind}"] for kind in ("stock", "last", "decode")}
        row.update(decode_fields(item["model"], item["hardware"], limits))
    write("design", rows)


LIMIT_KINDS = ("stock", "last", "chunk", "decode")
CHUNK_SIZES = (128, 256, 512, 1024, 2048, 4096, 8192)  # 8192 covers the prompt: a single pass


def chunk(workers: int) -> None:
    """Prefill in chunks (project_param.prefill_chunk), the engine-side companion of the
    rolling KV buffer: what limits the batch once the prompt is no longer pushed through
    the model in one pass, and what the chunk size costs.

    cs_chunk.csv: prompt 8K / 32K / 128K, dense and sliding window. The largest batch
    under four memory assumptions (LIMIT_KINDS, each removes one transient of the one
    before) and the decode throughput at each. At 8K, one full run at the largest
    chunked batch gives what that batch costs in latency (the *_at_chunk_limit columns).
    Rows with what = "prefill" time the prefill of one sequence in one pass and in
    chunks of CHUNK.
    cs_chunk_size.csv: the required point (batch 16, prompt 8192) against the chunk size,
    with the output head on the last token: prefill time, peak memory, largest batch.
    """
    limit_jobs, prefill_jobs = [], []
    for prompt in GRID_PROMPTS:
        for variant, block in VARIANTS:
            limit_jobs.append(job({"study": "chunk", "what": "limits", "variant": variant, "prompt": prompt},
                                  model_dict(batch=1, prompt=prompt, output=OUTPUT, window=block),
                                  timing=False, limits=LIMIT_KINDS))
            for passes, project_param in (("one", LAST), ("chunks", {**LAST, "prefill_chunk": CHUNK})):
                prefill_jobs.append(job(
                    {"study": "chunk", "what": "prefill", "variant": variant, "passes": passes},
                    model_dict(batch=1, prompt=prompt, output=OUTPUT, window=block, project_param=project_param)))
    size_jobs = [
        job({"study": "chunk_size", "variant": variant, "chunk": size},
            model_dict(batch=16, prompt=8192, output=OUTPUT, window=block,
                       project_param={**LAST, "prefill_chunk": size}), limit=True)
        for size in CHUNK_SIZES for variant, block in VARIANTS
    ]
    jobs = limit_jobs + prefill_jobs + size_jobs
    rows = collect("chunk", jobs, workers)
    for row, item in zip(rows, jobs):
        if row.get("what") == "limits":
            limits = {kind: row[f"max_batch_{kind}"] for kind in LIMIT_KINDS}
            row.update(decode_fields(item["model"], item["hardware"], limits))
            if row["prompt"] == 8192:
                full = run(with_batch(limit_model(item["model"], "chunk"), limits["chunk"]), item["hardware"])
                row.update({f"{key}_at_chunk_limit": full[key] for key in ("prefill_s", "ttft_s", "tpot_ms", "peak_gib")})
        elif row["study"] == "chunk_size":
            at_limit = decode_only(with_batch(item["model"], max(1, row["max_batch"])), item["hardware"])
            row["tokens_per_s_at_max_batch"] = at_limit["tokens_per_s"] if row["max_batch"] else 0.0
    write("chunk", [row for row in rows if row["study"] == "chunk"])
    write("chunk_size", [row for row in rows if row["study"] == "chunk_size"])


def breakdown() -> None:
    """Where the time goes at the required point (batch 16, prompt 8192): attention
    against everything else, for a decode step and for prefill. Written to
    project2/results/breakdown.json and checked against the full runs."""
    import contextlib
    import io
    import tempfile

    from inference_timing import TimeCalculationLLMInference
    from swa import _parse

    batch, prompt, window_size = 16, 8192, 1024
    model = model_dict(batch=batch, prompt=prompt, output=OUTPUT)
    with tempfile.TemporaryDirectory(prefix="swa_breakdown_") as workdir, contextlib.redirect_stdout(io.StringIO()):
        hw_config, model_config = _parse(model, A100, workdir)
        timing = TimeCalculationLLMInference(hw_config, model_config, "LLM", output_dir=workdir)
        local_layers = sum(timing.local_layer_mask())
        layers = timing.num_layers

        def decode_block(context):
            ops, parts = timing._build_decode_transformer_results(
                batch_size=batch, total_seq_len=context, use_moe_layer=False)
            return ops["attention"].total_forward_time(), parts["transformer_time_f"], parts["linear_softmax_f"]

        def prefill_block(window_tokens):
            ops, parts = timing.compute_all_gemm_and_node_times(
                batch, timing.vocab_size, timing.hidden_dim, prompt, timing.num_heads, timing.kv_heads,
                timing.intermediate_size, timing.hw_config.tech_config.core.num_bundles,
                use_moe_override=False, attention_window=window_tokens)
            return (ops["attention"].total_forward_time(), parts["transformer_time_f"],
                    parts["linear_softmax_f"] + parts["embedding_f"])

        out = {"batch": batch, "prompt": prompt, "window_size": window_size, "layers": layers,
               "local_layers": local_layers}
        for phase, block, wide, narrow in (("decode_step", decode_block, prompt + 1, window_size),
                                           ("prefill", prefill_block, None, window_size)):
            attention_global, layer_global, head = block(wide)
            attention_local, layer_local, _ = block(narrow)
            other = layer_global - attention_global  # per layer: projections, feed-forward, norms
            out[phase] = {
                "dense": {"attention": layers * attention_global, "other_layer_work": layers * other, "head": head},
                "swa": {"attention": (layers - local_layers) * attention_global + local_layers * attention_local,
                        "other_layer_work": layers * other, "head": head},
                "attention_per_global_layer": attention_global,
                "attention_per_local_layer": attention_local,
                "other_per_layer": other,
            }
    for name, block in (("dense", DENSE), ("swa", window(window_size, 6))):
        full = run(model_dict(batch=batch, prompt=prompt, output=OUTPUT, window=block))
        for phase, measured in (("prefill", full["prefill_s"]), ("decode_step", full["decode_samples"][0][2])):
            total = sum(out[phase][name].values())
            assert abs(total - measured) <= 1e-6 * measured, (name, phase, total, measured)
            out[phase][name]["total"] = measured
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "breakdown.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[breakdown] wrote project2/results/breakdown.json", flush=True)


STUDIES = {
    "common": study_common,
    "msa": study_msa,
    "prompt": study_prompt,
    "window": study_window,
    "memory": study_memory,
    "batch": study_batch,
    "hardware": study_hardware,
    "models": study_models,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    special = {"breakdown": lambda workers: breakdown(), "grid": grid, "design": design, "chunk": chunk}
    parser.add_argument("studies", nargs="+", choices=["all", *special, *STUDIES])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    names = [*special, *STUDIES] if "all" in args.studies else args.studies
    for name in names:
        if name in special:
            special[name](args.workers)
        else:
            execute(name, STUDIES[name](), args.workers)


if __name__ == "__main__":
    main()
