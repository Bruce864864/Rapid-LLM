"""Project 2 (sliding-window attention): run RAPID-LLM in-process and collect the numbers.

This file only drives the simulator. The model itself lives in the simulator
(config.py, inference_timing.py, train_timing.py, memory_estimation.py,
simulate_inference_graph.py, llm_util.py).

    from swa import model_dict, run, decode_only, max_batch
    point = model_dict(batch=16, prompt=8192, output=128)                  # Gemma 3 4B as shipped (5:1, w = 1024)
    dense = model_dict(batch=16, prompt=8192, output=128, window=DENSE)    # every layer global
    print(run(point)["tpot_ms"], run(dense)["tpot_ms"], max_batch(point)["max_batch"])

Every setting goes into the model config, as the course asks; the hardware YAML is
only read.
"""

from __future__ import annotations

import contextlib
import copy
import io
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import config  # noqa: E402
import extended_timing  # noqa: E402
from inference_timing import TimeCalculationLLMInference  # noqa: E402
from memory_estimation import estimate_memory  # noqa: E402

A100 = "configs/hardware-config/course_project/a100_80GB_1gpu.yaml"
H100 = "configs/hardware-config/course_project/H100_SXM5_80GB.yaml"
GEMMA_3_4B = "configs/model-config/course_project/gemma_3_4b_inf.yaml"

KEEP = "keep"  # leave the window block of the base config as it is
DENSE = None  # delete the window block: every layer global
GIB = float(1024 ** 3)


def window(window_size: int = 1024, local_global_interval: int = 6, last_layer_global: bool = False) -> Dict[str, Any]:
    """A model_param.attention.window block. Interval N: every Nth layer is global
    (6 = Gemma 3's 5 local : 1 global, 2 = 1:1, 1 = all global, > num_layers = all local)."""
    return {
        "window_size": int(window_size),
        "local_global_interval": int(local_global_interval),
        "last_layer_global": bool(last_layer_global),
    }


def _repo_path(path: str) -> str:
    candidate = Path(path)
    return str(candidate if candidate.is_absolute() else REPO / candidate)


def _merge(target: Dict[str, Any], updates: Dict[str, Any]) -> None:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _merge(target[key], value)
        else:
            target[key] = copy.deepcopy(value)


def model_dict(
    base: str = GEMMA_3_4B,
    *,
    batch: int,
    prompt: int,
    output: int,
    window: Any = KEEP,
    sample_every: Optional[int] = None,
    project_param: Optional[Dict[str, Any]] = None,
    model_param: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """The base model YAML as a dict with batch, prompt and output length set.

    seq_len is prompt + output, as RAPID-LLM defines it. `window` is KEEP, DENSE or a
    block from window(). `model_param` is merged into the model_param block (for case
    studies on other model shapes); `project_param` becomes the project_param block.
    """
    with open(_repo_path(base), "r", encoding="utf-8") as handle:
        model = yaml.safe_load(handle)
    params = model["model_param"]
    params["global_batch_size"] = int(batch)
    params["seq_len"] = int(prompt) + int(output)
    params["decode_len"] = int(output)
    if model_param:
        _merge(params, model_param)
    if window is DENSE:
        params["attention"].pop("window", None)
    elif window is not KEEP:
        params["attention"]["window"] = dict(window)
    if sample_every is not None:
        model.setdefault("inference_param", {})["sample_every"] = int(sample_every)
    if project_param:
        model["project_param"] = copy.deepcopy(project_param)
    return model


def _parse(model: Dict[str, Any], hardware: str, workdir: str):
    model_path = os.path.join(workdir, "model.yaml")
    with open(model_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(model, handle, sort_keys=False)
    hw_config = config.parse_config(_repo_path(hardware), config_type="hardware")
    model_config = config.parse_config(model_path, config_type="LLM")
    config.validate_configs(hw_config, model_config)
    return hw_config, model_config


@contextlib.contextmanager
def _native_gemm_only():
    """Skip the extended-roofline GEMM backend for the duration of the block.

    Peak memory does not depend on any kernel time, and the backend's per-tile
    accounting is what makes a large prefill slow to price. Only memory-only
    estimates use this; tests/test_sliding_window.py checks that the peaks match a
    full run.
    """
    original = extended_timing.create
    extended_timing.create = lambda hw_config: None
    try:
        yield
    finally:
        extended_timing.create = original


def run(model: Dict[str, Any], hardware: str = A100, *, quiet: bool = True) -> Dict[str, Any]:
    """One full inference run (prefill, decode, peak memory)."""
    with tempfile.TemporaryDirectory(prefix="swa_run_") as workdir:
        hw_config, model_config = _parse(model, hardware, workdir)
        timing = TimeCalculationLLMInference(hw_config, model_config, "LLM", output_dir=workdir)
        log = io.StringIO()
        with contextlib.redirect_stdout(log if quiet else sys.stdout):
            result = timing.calc_total_inference_time()
        params = model["model_param"]
        batch = int(params["global_batch_size"])
        output = int(params["decode_len"])
        prompt = int(params["seq_len"]) - output
        decode_s = float(result["decode_time"])
        tpot_s = decode_s / output if output else 0.0
        capacity = timing.memory_capacity_per_device_gb
        return {
            "batch": batch,
            "prompt": prompt,
            "output": output,
            "local_layers": int(result["local_layers"]),
            "msa_layers": int(result["msa_layers"]),
            "num_layers": int(params["num_layers"]),
            "prefill_s": float(result["prefill_time"]),
            "prefill_passes": max(1, len(timing.prefill_chunk_passes(prompt))),  # > 1 with project_param.prefill_chunk
            "decode_s": decode_s,
            "ttft_s": float(result["time_to_first_token"]),
            "tpot_ms": 1e3 * tpot_s,  # time per output token: one decode step for the whole batch
            "tokens_per_s": (batch / tpot_s) if tpot_s else 0.0,  # decode throughput over the batch
            "prefill_peak_gib": float(timing.memory_prefill_peak_gb),
            "decode_peak_gib": float(timing.memory_decode_peak_gb),
            "peak_gib": float(timing.memory_peak_gb),
            "capacity_gib": float(capacity) if capacity is not None else None,
            "fits": not bool(timing.memory_capacity_exceeded),
            "kv_gib": float(result["kv_cache_resident_bytes"]) / GIB,
            "kv_fetch_gib": float(result["kv_cache_decode_fetch_bytes"]) / GIB,
            "decode_samples": list(result["decode_samples"]),
        }


def decode_only(model: Dict[str, Any], hardware: str = A100) -> Dict[str, Any]:
    """Decode timing without pricing prefill: the sampled decode steps and their integral.

    The decode numbers are the ones run() returns (a test checks it). Batch sweeps use
    this because pricing a large prefill takes minutes and decode does not depend on it.
    """
    with tempfile.TemporaryDirectory(prefix="swa_dec_") as workdir:
        hw_config, model_config = _parse(model, hardware, workdir)
        timing = TimeCalculationLLMInference(hw_config, model_config, "LLM", output_dir=workdir)
        with contextlib.redirect_stdout(io.StringIO()):
            decode_s, _energy, samples = timing.calc_decode_time()
    params = model["model_param"]
    batch = int(params["global_batch_size"])
    output = int(params["decode_len"])
    tpot_s = float(decode_s) / output if output else 0.0
    return {
        "batch": batch,
        "prompt": int(params["seq_len"]) - output,
        "output": output,
        "decode_s": float(decode_s),
        "tpot_ms": 1e3 * tpot_s,
        "tokens_per_s": (batch / tpot_s) if tpot_s else 0.0,
        "decode_samples": [(item.step_id, item.current_seq_len, item.execution_time) for item in samples],
    }


def peak_memory(model: Dict[str, Any], hardware: str = A100) -> Dict[str, Any]:
    """Peak memory only (no timing): RAPID-LLM's own memory-only estimate."""
    with tempfile.TemporaryDirectory(prefix="swa_mem_") as workdir:
        with _native_gemm_only():
            hw_config, model_config = _parse(model, hardware, workdir)
            with contextlib.redirect_stdout(io.StringIO()):
                summary = estimate_memory(hw_config, model_config, mode="LLM", output_dir=workdir)
    return {
        "prefill_peak_gib": float(summary["prefill_peak_gb"]),
        "decode_peak_gib": float(summary["decode_peak_gb"]),
        "peak_gib": float(summary["max_peak_gb"]),
        "capacity_gib": float(summary["capacity_gb"]),
    }


def max_batch(
    model: Dict[str, Any],
    hardware: str = A100,
    *,
    usable_fraction: float = 1.0,
    limit: int = 1 << 20,
    phase: str = "peak",
) -> Dict[str, Any]:
    """Largest batch whose peak memory fits the GPU (peak <= usable_fraction * capacity).

    phase="peak" (default) uses the larger of the prefill and decode peaks, which is what
    RAPID-LLM reports. phase="decode" uses the decode peak alone (weights, KV cache and
    one token of activations): the limit an engine reaches when its prefill never holds
    more than the decode phase does, for example by prefilling in small chunks.

    Every answer is checked on RAPID-LLM's own memory estimate: the batch returned
    fits and the next one does not. To get there quickly the first guess assumes the
    prefill and decode peaks each grow linearly with the batch (weights are fixed, KV
    cache and activations are per sequence), which two estimates pin down; the guess
    is then walked up or down until it is right. Returns max_batch = 0 when even one
    sequence does not fit.
    """
    if phase not in ("peak", "decode"):
        raise ValueError("phase must be 'peak' or 'decode'")
    cache: Dict[int, Dict[str, Any]] = {}

    def peak(batch: int) -> Dict[str, Any]:
        if batch not in cache:
            trial = copy.deepcopy(model)
            trial["model_param"]["global_batch_size"] = int(batch)
            info = peak_memory(trial, hardware)
            if phase == "decode":
                info = dict(info, peak_gib=info["decode_peak_gib"])
            cache[batch] = info
        return cache[batch]

    def fits(batch: int) -> bool:
        info = peak(batch)
        return info["peak_gib"] <= usable_fraction * info["capacity_gib"]

    if not fits(1):
        return {"max_batch": 0, "peak_gib": None, "next_peak_gib": peak(1)["peak_gib"],
                "capacity_gib": peak(1)["capacity_gib"], "per_sequence_gib": None, "fixed_gib": None}
    budget = usable_fraction * peak(1)["capacity_gib"]
    guess = limit
    for key in (("decode_peak_gib",) if phase == "decode" else ("prefill_peak_gib", "decode_peak_gib")):
        slope = peak(2)[key] - peak(1)[key]
        if slope > 0:
            guess = min(guess, int((budget - (peak(1)[key] - slope)) // slope))
    low = max(1, min(guess, limit))
    while low > 1 and not fits(low):
        low -= 1
    while low < limit and fits(low + 1):
        low += 1
    best, following = peak(low), peak(low + 1)
    per_sequence = following["peak_gib"] - best["peak_gib"]
    return {
        "max_batch": low,
        "peak_gib": best["peak_gib"],  # peak at the largest batch that fits
        "next_peak_gib": following["peak_gib"],  # peak one sequence later (does not fit)
        "capacity_gib": best["capacity_gib"],
        "per_sequence_gib": per_sequence,  # memory one more sequence costs near the limit
        "fixed_gib": best["peak_gib"] - low * per_sequence,  # what is left at batch 0: weights
    }
