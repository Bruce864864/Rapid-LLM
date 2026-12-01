"""Project 2: sliding-window attention (local and global layers).

The model is checked against things that can be worked out by hand: the layer rule,
the dense limit (a window that does not bind must change nothing), the number of
FlashAttention tiles in the band, the per-layer KV-cache bytes, and the decode-step
time as a sum over layer kinds.
"""

import copy
import sys
import tempfile
from pathlib import Path

import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "project2"))

import config  # noqa: E402
import swa  # noqa: E402
from inference_timing import TimeCalculationLLMInference  # noqa: E402
from simulate_inference_graph import DecodeGraph  # noqa: E402

HW = "configs/hardware-config/course_project/a100_80GB_1gpu.yaml"
GEMMA = PROJECT_ROOT / "configs" / "model-config" / "course_project" / "gemma_3_4b_inf.yaml"
GIB = float(1024 ** 3)

NUM_LAYERS = 12
BATCH = 2
KV_HEADS = 2
HEAD_DIM = 64
# K and V, kv_heads x head_dim values of 2 bytes (bf16), for every sequence of the batch.
KV_BYTES_PER_TOKEN_LAYER = 2 * KV_HEADS * HEAD_DIM * 2 * BATCH


def small_model(*, window=None, prompt=768, output=16, flash=True, moe=False, sample_every=-1, run_type="inference"):
    """A 12-layer GQA model small enough to price in well under a second."""
    attention = {
        "attention_type": "gqa",
        "num_heads": 4,
        "kv_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "use_flashattention": flash,
        "attention_tile_size": 64,
    }
    if window is not None:
        attention["window"] = dict(window)
    model_param = {
        "mode": "LLM",
        "run_type": run_type,
        "model_type": "llama",
        "tied_embeddings": True,
        "global_batch_size": BATCH,
        "gradient_accumulation_steps": 1,
        "seq_len": prompt + output,
        "decode_len": output,
        "hidden_dim": 256,
        "num_layers": NUM_LAYERS,
        "vocab_size": 4096,
        "intermediate_size": 512,
        "attention": attention,
        "moe": {
            "num_experts": 4 if moe else 1,
            "top_k": 1,
            "moe_intermediate_size": 128 if moe else 512,
            "n_shared_experts": 0,
            "moe_layer_freq": 1,
            "first_k_dense_replace": 1 if moe else NUM_LAYERS,
        },
    }
    if run_type != "inference":
        model_param.pop("decode_len")
        model_param["seq_len"] = prompt
    return {"model_param": model_param, "inference_param": {"sample_every": sample_every}}


@pytest.fixture
def workdir():
    """A scratch directory for the parsed model YAML and the simulator's output files."""
    with tempfile.TemporaryDirectory(prefix="swa_test_") as path:
        yield Path(path)


def timing_object(model, workdir):
    hw_config, model_config = swa._parse(model, HW, str(workdir))
    return TimeCalculationLLMInference(hw_config, model_config, "LLM", output_dir=str(workdir))


def band_tiles(seq_len, q_tile, kv_tile, window=None):
    """(q tile, kv tile) pairs holding at least one (query, key) pair a causal layer
    computes, counted the slow way: key k is visible to query q when q - w < k <= q."""
    tiles = set()
    for q in range(seq_len):
        first_key = 0 if window is None else max(0, q - window + 1)
        for k in range(first_key, q + 1):
            tiles.add((q // q_tile, k // kv_tile))
    return len(tiles)


# ---------------------------------------------------------------- layer rule / config


def test_layer_rule_is_gemma3_five_local_one_global():
    window = config.AttentionWindowConfig(window_size=1024, local_global_interval=6, last_layer_global=False)
    mask = window.local_layer_mask(34)
    assert [idx for idx, is_local in enumerate(mask) if not is_local] == [5, 11, 17, 23, 29]
    assert sum(mask) == 29


def test_layer_rule_edge_cases():
    every_layer_global = config.AttentionWindowConfig(1024, 1, False)
    assert not any(every_layer_global.local_layer_mask(34))
    one_to_one = config.AttentionWindowConfig(1024, 2, False)
    assert one_to_one.local_layer_mask(6) == [True, False, True, False, True, False]
    all_local = config.AttentionWindowConfig(1024, 1000, False)
    assert all(all_local.local_layer_mask(34))
    forced_last = config.AttentionWindowConfig(1024, 6, True)
    assert forced_last.is_global_layer(33, 34) and not forced_last.is_global_layer(32, 34)


def test_course_gemma_config_is_no_longer_refused():
    hw_config = config.parse_config(str(PROJECT_ROOT / HW), config_type="hardware")
    model_config = config.parse_config(str(GEMMA), config_type="LLM")
    config.validate_configs(hw_config, model_config)
    window = model_config.model_config.attention.window
    assert (window.window_size, window.local_global_interval, window.last_layer_global) == (1024, 6, False)


def test_window_is_refused_where_it_is_not_priced(workdir):
    training = small_model(window=swa.window(128, 6), run_type="training")
    with pytest.raises(ValueError, match="inference"):
        swa._parse(training, HW, str(workdir))

    with open(PROJECT_ROOT / "configs" / "model-config" / "minicpm3_4b_inf.yaml", "r", encoding="utf-8") as handle:
        mla = yaml.safe_load(handle)
    assert mla["model_param"]["attention"]["attention_type"] == "mla"
    mla["model_param"]["attention"]["window"] = swa.window(128, 6)
    with pytest.raises(ValueError, match="mha"):
        swa._parse(mla, HW, str(workdir))

    unknown_key = small_model(window={**swa.window(128, 6), "stride": 2})
    with pytest.raises(ValueError, match="stride"):
        swa._parse(unknown_key, HW, str(workdir))


# ---------------------------------------------------------------- the dense limit


@pytest.mark.parametrize(
    "window",
    [
        swa.window(128, 1),  # every layer global
        swa.window(768 + 16, 6),  # the window covers prompt + output
        swa.window(1 << 20, 1000),  # all local, but the window never binds
    ],
)
def test_a_window_that_does_not_bind_reproduces_dense_exactly(window):
    dense = swa.run(small_model())
    windowed = swa.run(small_model(window=window))
    for key in ("prefill_s", "decode_s", "ttft_s", "prefill_peak_gib", "decode_peak_gib", "peak_gib", "kv_gib"):
        assert windowed[key] == dense[key], key
    assert windowed["decode_samples"] == dense["decode_samples"]


def test_without_flash_attention_the_dense_limit_also_holds():
    dense = swa.run(small_model(flash=False))
    windowed = swa.run(small_model(flash=False, window=swa.window(768 + 16, 6)))
    assert (windowed["prefill_s"], windowed["decode_s"], windowed["peak_gib"]) == (
        dense["prefill_s"], dense["decode_s"], dense["peak_gib"])


# ---------------------------------------------------------------- decode


def test_decode_step_is_global_layers_at_context_plus_local_layers_at_window(workdir):
    window_size, prompt, output = 128, 768, 16
    dense = swa.run(small_model(prompt=prompt, output=output))
    windowed = swa.run(small_model(prompt=prompt, output=output, window=swa.window(window_size, 6)))
    assert windowed["local_layers"] == 10  # 12 layers, layers 5 and 11 global

    timing = timing_object(small_model(prompt=prompt, output=output), workdir)

    def block_time(context):
        _, breakdown = timing._build_decode_transformer_results(
            batch_size=BATCH, total_seq_len=context, use_moe_layer=False)
        return breakdown["transformer_time_f"]

    for (step, context, dense_time), (_, _, windowed_time) in zip(dense["decode_samples"], windowed["decode_samples"]):
        assert context == prompt + step + 1
        saved = 10 * (block_time(context) - block_time(window_size))
        assert saved > 0
        assert windowed_time == pytest.approx(dense_time - saved, rel=1e-9)


def test_decode_prices_the_step_where_the_context_reaches_the_window():
    # Gemma 3 4B, prompt 960, w = 1024, output 128: the 29 local layers stop growing
    # at step 63 (context 1024); after that only the 5 global layers read more KV.
    prompt, output, window_size = 960, 128, 1024
    sampled = swa.run(swa.model_dict(batch=16, prompt=prompt, output=output))
    assert [(step, context) for step, context, _ in sampled["decode_samples"]] == [
        (0, prompt + 1), (window_size - prompt - 1, window_size), (output - 1, prompt + output)]

    fine = swa.run(swa.model_dict(batch=16, prompt=prompt, output=output, sample_every=16))
    time_at = {step: time for step, _, time in fine["decode_samples"]}
    assert sorted(time_at) == [0, 15, 31, 47, 63, 79, 95, 111, 127]
    growth_before = (time_at[63] - time_at[47]) / 16  # seconds per extra context token
    growth_after = (time_at[79] - time_at[63]) / 16
    assert growth_after > 0
    assert growth_before / growth_after == pytest.approx(34 / 5, rel=0.02)  # 34 layers grow, then 5

    # Three samples now integrate as well as nine; first and last alone miss the bend.
    assert sampled["decode_s"] == pytest.approx(fine["decode_s"], rel=1e-5)
    first, last = time_at[0], time_at[127]
    first_and_last_only = first + 0.5 * (first + last) * (output - 1)
    assert abs(first_and_last_only - fine["decode_s"]) > 20 * abs(sampled["decode_s"] - fine["decode_s"])


def test_every_decode_step_can_be_sampled():
    # sample_every = 1 used to list step 0 twice and fail in the integration.
    result = swa.run(small_model(prompt=96, output=8, window=swa.window(128, 6), sample_every=1))
    assert [step for step, _, _ in result["decode_samples"]] == list(range(8))


def test_no_extra_decode_sample_when_the_window_is_already_full(workdir):
    model = small_model(prompt=768, output=16, window=swa.window(128, 6))
    hw_config, model_config = swa._parse(model, HW, str(workdir))
    timing = TimeCalculationLLMInference(hw_config, model_config, "LLM", output_dir=str(workdir))
    graph = DecodeGraph.__new__(DecodeGraph)
    graph.model_config = model_config
    graph.config = type("Cfg", (), {"sample_every": 2**31 - 1, "decode_len": 16, "seq_len": 768,
                                    "num_layers": timing.num_layers})()
    assert graph._generate_sample_points() == [0, 15]


# ---------------------------------------------------------------- prefill


@pytest.mark.parametrize("seq_len", [768, 1000])
def test_prefill_flash_kernel_counts_exactly_the_tiles_of_the_band(workdir, seq_len):
    timing = timing_object(small_model(prompt=seq_len), workdir)
    num_sms = timing.hw_config.tech_config.core.num_bundles
    kv_tile = timing.attention_tile_size
    q_tile = min(kv_tile, HEAD_DIM)

    def kernel_time(window):
        return timing.flash_attention_kernel_forward(
            BATCH, timing.hidden_dim, seq_len, timing.num_heads, timing.kv_heads, num_sms,
            attention_window=window)[0]

    # time = fixed part + (cost of one tile) x tiles, so tile counts follow from time ratios
    windows = (1, 64, 65, 100, 128, 129, 193, 500)
    tiles = {w: band_tiles(seq_len, q_tile, kv_tile, w) for w in (None,) + windows}
    assert tiles[None] > tiles[500] > tiles[193] > tiles[100] > tiles[64] > tiles[1]
    assert tiles[1] == -(-seq_len // q_tile)  # a window of one token: the diagonal tiles only
    full, narrow = kernel_time(None), kernel_time(1)
    for w in windows:
        expected = (tiles[w] - tiles[1]) / (tiles[None] - tiles[1])
        assert (kernel_time(w) - narrow) / (full - narrow) == pytest.approx(expected, rel=1e-9, abs=1e-12), w
    # A window as long as the prompt is the full causal triangle.
    assert kernel_time(seq_len) == full
    assert kernel_time(seq_len + 5000) == full


def test_prefill_local_block_differs_from_global_only_in_attention(workdir):
    prompt, window_size = 768, 128
    timing = timing_object(small_model(prompt=prompt, window=swa.window(window_size, 6)), workdir)
    num_sms = timing.hw_config.tech_config.core.num_bundles
    args = (BATCH, timing.vocab_size, timing.hidden_dim, prompt, timing.num_heads, timing.kv_heads,
            timing.intermediate_size, num_sms)
    global_ops, global_breakdown = timing.compute_all_gemm_and_node_times(*args, use_moe_override=False)
    local_ops, local_breakdown = timing.compute_all_gemm_and_node_times(
        *args, use_moe_override=False, attention_window=window_size)
    for name in global_ops:
        if name != "attention":
            assert local_ops[name].total_forward_time() == global_ops[name].total_forward_time(), name
    attention_saved = global_ops["attention"].total_forward_time() - local_ops["attention"].total_forward_time()
    assert attention_saved > 0
    assert global_breakdown["transformer_time_f"] - local_breakdown["transformer_time_f"] == pytest.approx(
        attention_saved, rel=1e-9)

    blocks, kinds = timing._window_prefill_blocks(
        batch_size=BATCH, vocab_size=timing.vocab_size, hidden_dim=timing.hidden_dim, prefill_len=prompt,
        num_heads=timing.num_heads, kv_heads=timing.kv_heads, intermediate_size=timing.intermediate_size,
        num_SMs=num_sms)
    assert kinds == ("local",) * 5 + ("dense",) + ("local",) * 5 + ("dense",)
    assert blocks["local"][1]["transformer_time_f"] == local_breakdown["transformer_time_f"]

    dense = swa.run(small_model(prompt=prompt))
    windowed = swa.run(small_model(prompt=prompt, window=swa.window(window_size, 6)))
    assert dense["prefill_s"] - windowed["prefill_s"] == pytest.approx(10 * attention_saved, rel=1e-9)


def test_prefill_without_flash_attention_uses_window_keys_per_query(workdir):
    prompt, window_size = 768, 128
    dense = swa.run(small_model(prompt=prompt, flash=False))
    windowed = swa.run(small_model(prompt=prompt, flash=False, window=swa.window(window_size, 6)))
    assert windowed["prefill_s"] < dense["prefill_s"]

    timing = timing_object(small_model(prompt=prompt, flash=False), workdir)
    import llm_util

    shapes = llm_util.process_gemm_shapes(
        timing, BATCH, prompt, timing.hidden_dim, timing.num_heads, timing.kv_heads,
        timing.intermediate_size, timing.vocab_size, key_len=window_size)
    assert shapes["attention_score"][-1] == window_size
    assert shapes["attention_output"][-2] == window_size
    dense_shapes = llm_util.process_gemm_shapes(
        timing, BATCH, prompt, timing.hidden_dim, timing.num_heads, timing.kv_heads,
        timing.intermediate_size, timing.vocab_size)
    assert dense_shapes["attention_score"][-1] == prompt
    assert {k: v for k, v in shapes.items() if not k.startswith("attention")} == {
        k: v for k, v in dense_shapes.items() if not k.startswith("attention")}


# ---------------------------------------------------------------- memory


def test_kv_cache_bytes_by_layer(workdir):
    prompt, output, window_size = 768, 16, 128
    model = small_model(prompt=prompt, output=output, window=swa.window(window_size, 6))
    timing = timing_object(model, workdir)
    assert timing.kv_cache_tokens_by_layer(900) == [128] * 5 + [900] + [128] * 5 + [900]
    assert timing.kv_cache_tokens_by_layer(100) == [100] * NUM_LAYERS

    from memory_estimation import MemoryEstimator

    data = MemoryEstimator(timing).build_memory_data(
        mode="inference", batch_size=BATCH, seq_len=prompt, kv_cache_tokens=prompt)
    assert data["kv_cache_bytes_by_layer"] == [
        KV_BYTES_PER_TOKEN_LAYER * tokens for tokens in timing.kv_cache_tokens_by_layer(prompt)]
    assert data["kv_cache_bytes_per_layer"] == KV_BYTES_PER_TOKEN_LAYER * prompt

    unbound = MemoryEstimator(timing).build_memory_data(
        mode="inference", batch_size=BATCH, seq_len=100, kv_cache_tokens=100)
    assert "kv_cache_bytes_by_layer" not in unbound  # dense path untouched while the window does not bind

    dense_timing = timing_object(small_model(prompt=prompt, output=output), workdir)
    assert "kv_cache_bytes_by_layer" not in MemoryEstimator(dense_timing).build_memory_data(
        mode="inference", batch_size=BATCH, seq_len=prompt, kv_cache_tokens=prompt)


def test_peak_memory_drops_by_exactly_the_kv_the_local_layers_no_longer_keep():
    prompt, output, window_size = 768, 16, 128
    dense = swa.run(small_model(prompt=prompt, output=output))
    windowed = swa.run(small_model(prompt=prompt, output=output, window=swa.window(window_size, 6)))
    local_layers = 10
    for key, context in (("prefill_peak_gib", prompt), ("decode_peak_gib", prompt + output)):
        saved = local_layers * KV_BYTES_PER_TOKEN_LAYER * (context - window_size) / GIB
        assert dense[key] - windowed[key] == pytest.approx(saved, rel=1e-9), key
    assert dense["kv_gib"] == pytest.approx(NUM_LAYERS * KV_BYTES_PER_TOKEN_LAYER * (prompt + output) / GIB)
    assert windowed["kv_gib"] == pytest.approx(
        KV_BYTES_PER_TOKEN_LAYER * (2 * (prompt + output) + 10 * window_size) / GIB)


def test_all_local_model_without_flash_attention_never_builds_a_full_score_matrix(workdir):
    prompt, window_size = 768, 128
    all_local = small_model(prompt=prompt, flash=False, window=swa.window(window_size, 1000))
    mixed = small_model(prompt=prompt, flash=False, window=swa.window(window_size, 6))
    assert timing_object(all_local, workdir).prefill_attention_key_len(prompt) == window_size
    assert timing_object(mixed, workdir).prefill_attention_key_len(prompt) is None

    from memory_estimation import MemKind, MemoryEstimator

    def attention_transient_bytes(model):
        data = MemoryEstimator(timing_object(model, workdir)).build_memory_data(
            mode="inference", batch_size=BATCH, seq_len=prompt, kv_cache_tokens=prompt)
        return data["transient_bytes_by_kind"][MemKind.ATTENTION]

    dense_bytes = attention_transient_bytes(small_model(prompt=prompt, flash=False))
    # one global layer is enough to need the full prompt x prompt score matrix
    assert attention_transient_bytes(mixed) == dense_bytes
    # 4 query heads, 2-byte scores: prompt x prompt shrinks to prompt x window
    score_bytes_saved = BATCH * 4 * prompt * (prompt - window_size) * 2
    assert dense_bytes - attention_transient_bytes(all_local) == score_bytes_saved


def test_memory_only_estimate_matches_the_full_run():
    for model in (small_model(), small_model(window=swa.window(128, 6))):
        full = swa.run(model)
        quick = swa.peak_memory(model)
        for key in ("prefill_peak_gib", "decode_peak_gib", "peak_gib", "capacity_gib"):
            assert quick[key] == pytest.approx(full[key], rel=1e-12), key


def test_max_batch_is_the_last_batch_that_fits():
    model = small_model(window=swa.window(128, 6))
    budget = 0.002  # 0.16 GiB of the 80 GiB card, so the search stays small
    found = swa.max_batch(model, usable_fraction=budget)
    assert found["max_batch"] >= 1

    def peak(batch):
        trial = copy.deepcopy(model)
        trial["model_param"]["global_batch_size"] = batch
        return swa.peak_memory(trial)["peak_gib"]

    limit = budget * found["capacity_gib"]
    assert peak(found["max_batch"]) <= limit < peak(found["max_batch"] + 1)
    assert found["peak_gib"] == peak(found["max_batch"])
    dense_found = swa.max_batch(small_model(), usable_fraction=budget)
    assert dense_found["max_batch"] <= found["max_batch"]
    assert swa.max_batch(model, usable_fraction=1e-9)["max_batch"] == 0


# ---------------------------------------------------------------- MoE feed-forward layers


def test_local_layers_of_a_moe_model_keep_their_own_feed_forward_kind(workdir):
    window_size, prompt, output = 128, 768, 16
    model = small_model(prompt=prompt, output=output, moe=True, window=swa.window(window_size, 3))
    timing = timing_object(model, workdir)
    # layer 0 has a dense feed-forward, the others are MoE; layers 2, 5, 8, 11 are global
    assert timing._window_layer_block_kinds() == (
        "local", "local_moe", "moe", "local_moe", "local_moe", "moe",
        "local_moe", "local_moe", "moe", "local_moe", "local_moe", "moe")
    blocks, kinds = timing._window_decode_blocks(batch_size=BATCH, total_seq_len=prompt + 1)
    assert set(blocks) == {"local", "local_moe"} and len(kinds) == NUM_LAYERS

    dense = swa.run(small_model(prompt=prompt, output=output, moe=True))
    windowed = swa.run(model)
    assert windowed["tpot_ms"] < dense["tpot_ms"]
    assert windowed["prefill_s"] < dense["prefill_s"]
    assert windowed["peak_gib"] < dense["peak_gib"]


# ---------------------------------------------------------------- case-study switch (project_param)


def test_prefill_logits_switch_is_off_by_default_and_only_touches_the_output_head(workdir):
    from memory_estimation import MemKind, MemoryEstimator

    prompt, vocab = 768, 4096
    plain = small_model(prompt=prompt, window=swa.window(128, 6))
    explicit_all = dict(plain, project_param={"prefill_logits": "all"})
    last = dict(plain, project_param={"prefill_logits": "last"})

    base, same, switched = swa.run(plain), swa.run(explicit_all), swa.run(last)
    assert same == base
    assert switched["decode_samples"] == base["decode_samples"]  # decode already computes one token
    assert switched["decode_peak_gib"] == base["decode_peak_gib"]
    assert switched["prefill_s"] < base["prefill_s"]
    assert switched["prefill_peak_gib"] < base["prefill_peak_gib"]

    def logits_bytes(model):
        data = MemoryEstimator(timing_object(model, workdir)).build_memory_data(
            mode="inference", batch_size=BATCH, seq_len=prompt, kv_cache_tokens=prompt)
        return data["transient_bytes_by_kind"][MemKind.SOFTMAX]

    assert logits_bytes(plain) == BATCH * prompt * vocab * 2
    assert logits_bytes(last) == BATCH * 1 * vocab * 2

    with pytest.raises(ValueError, match="prefill_logits"):
        swa.run(dict(plain, project_param={"prefill_logits": "first"}))


def test_flash_utilization_switch_is_off_by_default_and_scales_only_attention(workdir):
    prompt = 768
    plain = small_model(prompt=prompt, window=swa.window(128, 6))
    quarter = dict(plain, project_param={"flash_utilization": 0.25})  # RAPID-LLM's fixed value, spelled out
    measured = dict(plain, project_param={"flash_utilization": 0.75, "flash_utilization_band": 0.5})

    base, same, faster = swa.run(plain), swa.run(quarter), swa.run(measured)
    assert same == base
    assert faster["prefill_s"] < base["prefill_s"]
    assert faster["decode_samples"] == base["decode_samples"]  # decode does not use FlashAttention
    assert faster["peak_gib"] == base["peak_gib"]

    timing = timing_object(plain, workdir)
    sms = timing.hw_config.tech_config.core.num_bundles

    def kernel(window, params):
        timing.project_param = params
        return timing.flash_attention_kernel_forward(
            BATCH, timing.hidden_dim, prompt, timing.num_heads, timing.kv_heads, sms, attention_window=window)[0]

    stock_full, stock_band = kernel(None, {}), kernel(128, {})
    params = {"flash_utilization": 0.75, "flash_utilization_band": 0.5}
    assert kernel(None, params) < stock_full
    assert kernel(128, params) < stock_band
    assert kernel(128, {"flash_utilization": 0.75}) < kernel(128, params)  # the band has its own value
    # a window that covers the prompt is the triangle, so it takes the triangle's utilization
    assert kernel(prompt, params) == kernel(None, params)
    with pytest.raises(ValueError, match="flash_utilization"):
        kernel(None, {"flash_utilization": 1.5})


def test_decode_only_matches_the_full_run_and_decode_phase_limit_is_larger():
    model = small_model(window=swa.window(128, 6))
    full, quick = swa.run(model), swa.decode_only(model)
    assert quick["decode_samples"] == full["decode_samples"]
    assert quick["decode_s"] == full["decode_s"]
    assert quick["tpot_ms"] == full["tpot_ms"]

    budget = 0.002
    by_peak = swa.max_batch(model, usable_fraction=budget)
    by_decode = swa.max_batch(model, usable_fraction=budget, phase="decode")
    assert by_decode["max_batch"] > by_peak["max_batch"]  # prefill holds the logits and activations as well

    def decode_peak(batch):
        trial = copy.deepcopy(model)
        trial["model_param"]["global_batch_size"] = batch
        return swa.peak_memory(trial)["decode_peak_gib"]

    limit = budget * by_decode["capacity_gib"]
    assert decode_peak(by_decode["max_batch"]) <= limit < decode_peak(by_decode["max_batch"] + 1)


# ---------------------------------------------------------------- stretch: MiniMax Sparse Attention

MSA = {"msa": {"block_size": 32, "top_k": 4, "index_dim": 16, "layers": "global"}}  # budget 128 tokens


def test_msa_is_off_by_default_and_names_its_layers(workdir):
    dense = small_model()
    assert timing_object(dense, workdir).layer_attention_kinds() == ["global"] * NUM_LAYERS
    assert timing_object(dict(dense, project_param=MSA), workdir).layer_attention_kinds() == ["msa"] * NUM_LAYERS

    mixed = timing_object(dict(small_model(window=swa.window(64, 6)), project_param=MSA), workdir)
    assert mixed.layer_attention_kinds() == ["local"] * 5 + ["msa"] + ["local"] * 5 + ["msa"]
    assert mixed.kv_cache_tokens_by_layer(500) == [64] * 5 + [500] + [64] * 5 + [500]  # MSA keeps everything
    assert mixed.kv_read_tokens_by_layer(500) == [64] * 5 + [128] + [64] * 5 + [128]  # and reads its budget

    every_layer = dict(MSA["msa"], layers="all")
    all_msa = timing_object(dict(small_model(window=swa.window(64, 6)), project_param={"msa": every_layer}), workdir)
    assert all_msa.layer_attention_kinds() == ["msa"] * NUM_LAYERS

    for bad in ({"msa": {"block": 8}}, {"msa": {"top_k": 0}}, {"msa": {"layers": "some"}}):
        with pytest.raises(ValueError, match="msa"):
            timing_object(dict(dense, project_param=bad), workdir).layer_attention_kinds()


def test_msa_cuts_reads_not_memory(workdir):
    prompt, output, budget, index_dim = 768, 16, 128, 16
    dense = small_model(prompt=prompt, output=output)
    sparse = dict(dense, project_param=MSA)
    base, msa = swa.run(dense), swa.run(sparse)
    assert msa["msa_layers"] == NUM_LAYERS and msa["local_layers"] == 0

    # memory: the whole K/V stays, and every layer adds one index key per token (2 bytes per value)
    for key, context in (("prefill_peak_gib", prompt), ("decode_peak_gib", prompt + output)):
        index_gib = NUM_LAYERS * BATCH * context * index_dim * 2 / GIB
        assert msa[key] - base[key] == pytest.approx(index_gib, rel=1e-9), key

    # decode: a layer costs the block at its budget plus the index scan
    timing = timing_object(sparse, workdir)
    config = timing._msa_config()
    assert config["budget"] == budget

    def block_time(context):
        return timing._build_decode_transformer_results(
            batch_size=BATCH, total_seq_len=context, use_moe_layer=False)[1]["transformer_time_f"]

    for (step, context, dense_time), (_, _, msa_time) in zip(base["decode_samples"], msa["decode_samples"]):
        index_scan = timing._msa_decode_index_time(config, BATCH, context)
        assert index_scan > 0
        expected = dense_time - NUM_LAYERS * (block_time(context) - block_time(budget) - index_scan)
        assert msa_time == pytest.approx(expected, rel=1e-9)


def test_msa_below_its_budget_only_adds_the_index_cost():
    # prompt + output never exceeds the budget of 128 tokens: nothing to skip, the index is still paid
    dense = small_model(prompt=96, output=16)
    msa = swa.run(dict(dense, project_param=MSA))
    base = swa.run(dense)
    assert msa["tpot_ms"] > base["tpot_ms"]
    assert msa["prefill_s"] > base["prefill_s"]
    assert msa["peak_gib"] > base["peak_gib"]


def test_window_and_msa_together_on_gemma_3_4b():
    # At the required point the reads are large enough for the index to pay for itself.
    gemma_msa = {"msa": {"block_size": 128, "top_k": 16, "index_dim": 128, "layers": "global"}}

    def step_ms(block, project_param=None):
        return swa.decode_only(swa.model_dict(batch=16, prompt=8192, output=128, window=block,
                                              project_param=project_param))["tpot_ms"]

    t_dense, t_window = step_ms(swa.DENSE), step_ms(swa.KEEP)
    t_msa, t_both = step_ms(swa.DENSE, gemma_msa), step_ms(swa.KEEP, gemma_msa)
    assert t_both < t_window < t_msa < t_dense

    # on the small model: the two MSA layers add their index keys, nothing shrinks further
    window_only = small_model(prompt=768, window=swa.window(64, 6))
    kv_window, kv_both = swa.run(window_only)["kv_gib"], swa.run(dict(window_only, project_param=MSA))["kv_gib"]
    assert kv_both > kv_window


# ---------------------------------------------------------------- case study: prefill in chunks

LAST = {"prefill_logits": "last"}


def pass_tiles(offset, tokens, q_tile, kv_tile, window=None):
    """Tiles of one prefill pass, counted the slow way: `tokens` queries that follow
    `offset` cached tokens. Query tiles start at the pass, key tiles at token 0."""
    tiles = set()
    for q in range(offset, offset + tokens):
        first_key = 0 if window is None else max(0, q - window + 1)
        for k in range(first_key, q + 1):
            tiles.add(((q - offset) // q_tile, k // kv_tile))
    return len(tiles)


def test_prefill_chunk_is_off_by_default_and_a_chunk_that_covers_the_prompt_changes_nothing(workdir):
    prompt = 768
    plain = small_model(prompt=prompt, window=swa.window(128, 6))
    base = swa.run(plain)
    assert base["prefill_passes"] == 1
    assert swa.run(dict(plain, project_param={"prefill_chunk": prompt})) == base
    assert swa.run(dict(plain, project_param={"prefill_chunk": 4096})) == base

    assert timing_object(plain, workdir).prefill_chunk_passes(prompt) == []
    chunked = timing_object(dict(plain, project_param={"prefill_chunk": 320}), workdir)
    assert chunked.prefill_chunk_passes(prompt) == [(0, 320), (320, 320), (640, 128)]

    for bad in (0, -64, 1.5, "big", True):
        with pytest.raises(ValueError, match="prefill_chunk"):
            swa.run(dict(plain, project_param={"prefill_chunk": bad}))
    with pytest.raises(NotImplementedError, match="msa"):
        swa.run(dict(plain, project_param={"prefill_chunk": 320, **MSA}))
    with pytest.raises(NotImplementedError, match="FlashAttention"):
        swa.run(dict(small_model(prompt=prompt, flash=False), project_param={"prefill_chunk": 320}))


def test_a_prefill_pass_computes_the_tiles_of_its_own_rows_and_rereads_the_cache(workdir):
    prompt, tile = 768, 64
    timing = timing_object(small_model(prompt=prompt), workdir)
    sms = timing.hw_config.tech_config.core.num_bundles

    def kernel(tokens, window=None, offset=0):
        return timing.flash_attention_kernel_forward(
            BATCH, timing.hidden_dim, tokens, timing.num_heads, timing.kv_heads, sms,
            attention_window=window, attention_offset=offset)[0]

    # the kernel costs a fixed part plus the same amount for every tile
    per_tile = (kernel(2 * tile) - kernel(tile)) / (band_tiles(2 * tile, tile, tile) - 1)
    fixed = kernel(tile) - per_tile

    def cached_read(tokens):  # the cached K/V of both sequences, read from HBM once
        return timing.roofline(0, KV_BYTES_PER_TOKEN_LAYER * tokens, "cached_kv", mem_level=timing.num_levels - 1)

    assert kernel(prompt, None, 0) == kernel(prompt)  # no offset: the single pass, unchanged
    for window in (None, 128, 200):
        for offset, tokens in ((320, 320), (640, 128), (96, 100)):
            cached = offset if window is None else min(offset, window - 1)
            expected = fixed + per_tile * pass_tiles(offset, tokens, tile, tile, window) + cached_read(cached)
            assert kernel(tokens, window, offset) == pytest.approx(expected, rel=1e-9), (window, offset, tokens)

    # chunks that are whole tiles compute exactly the tiles of the single pass, no more
    for window in (None, 128):
        for chunk in (64, 192, 320):
            passes = [(start, min(chunk, prompt - start)) for start in range(0, prompt, chunk)]
            assert sum(pass_tiles(offset, tokens, tile, tile, window) for offset, tokens in passes) == band_tiles(
                prompt, tile, tile, window)


def test_chunked_prefill_time_is_the_sum_of_its_passes_and_decode_does_not_change(workdir):
    prompt, chunk, window_size = 768, 320, 128  # passes of 320, 320 and 128 tokens
    model = small_model(prompt=prompt, window=swa.window(window_size, 6))  # layers 5 and 11 are global
    chunked_model = dict(model, project_param={**LAST, "prefill_chunk": chunk})
    one_pass, chunked = swa.run(dict(model, project_param=LAST)), swa.run(chunked_model)
    assert chunked["prefill_passes"] == 3
    for key in ("decode_samples", "decode_peak_gib", "kv_gib", "tpot_ms"):
        assert chunked[key] == one_pass[key], key

    timing = timing_object(chunked_model, workdir)
    sms = timing.hw_config.tech_config.core.num_bundles

    def parts(tokens, offset, window):
        return timing.compute_all_gemm_and_node_times(
            BATCH, timing.vocab_size, timing.hidden_dim, tokens, timing.num_heads, timing.kv_heads,
            timing.intermediate_size, sms, use_moe_override=False,
            attention_window=window if window is not None and window < offset + tokens else None,
            attention_offset=offset)[1]

    expected = 0.0
    passes = timing.prefill_chunk_passes(prompt)
    for offset, tokens in passes:
        global_layer, local_layer = parts(tokens, offset, None), parts(tokens, offset, window_size)
        expected += global_layer["embedding_f"] + 2 * global_layer["transformer_time_f"]
        expected += 10 * local_layer["transformer_time_f"]
    expected += parts(passes[-1][1], passes[-1][0], None)["linear_softmax_f"]  # the head runs once, at the end
    assert chunked["prefill_s"] == pytest.approx(expected, rel=1e-9)

    # with RAPID-LLM's own output head (every prompt token) each pass runs it on its tokens
    assert swa.run(dict(model, project_param={"prefill_chunk": chunk}))["prefill_s"] > chunked["prefill_s"]


def test_chunked_prefill_holds_the_cache_and_one_chunk_of_activations():
    prompt, chunk = 768, 192
    cases = (
        (None, lambda context: NUM_LAYERS * context),
        (swa.window(128, 6), lambda context: 2 * context + 10 * min(context, 128)),
    )
    for block, kv_tokens in cases:
        chunked = dict(small_model(prompt=prompt, window=block), project_param={**LAST, "prefill_chunk": chunk})
        one_pass = dict(small_model(prompt=prompt, window=block), project_param=LAST)
        one_chunk = dict(small_model(prompt=chunk, window=block), project_param=LAST)
        peak = swa.run(chunked)["prefill_peak_gib"]
        # the last pass is a prefill of `chunk` tokens whose KV cache already holds the earlier ones
        earlier_kv = KV_BYTES_PER_TOKEN_LAYER * (kv_tokens(prompt) - kv_tokens(chunk)) / GIB
        assert peak == pytest.approx(swa.run(one_chunk)["prefill_peak_gib"] + earlier_kv, rel=1e-9)
        assert peak < swa.run(one_pass)["prefill_peak_gib"]
        assert swa.peak_memory(chunked)["prefill_peak_gib"] == pytest.approx(peak, rel=1e-12)  # memory-only path

    # an uneven split: the peak is the last full-length pass or the shorter final one
    uneven = dict(small_model(prompt=prompt, window=swa.window(128, 6)), project_param={**LAST, "prefill_chunk": 320})
    assert swa.peak_memory(uneven)["prefill_peak_gib"] == pytest.approx(swa.run(uneven)["prefill_peak_gib"], rel=1e-12)


def test_chunked_prefill_raises_the_batch_limit_towards_the_decode_phase_limit():
    model = small_model(prompt=768, window=swa.window(128, 6))
    budget = 0.002

    def limit(project_param=None, phase="peak"):
        trial = dict(model, project_param=project_param) if project_param else model
        return swa.max_batch(trial, usable_fraction=budget, phase=phase)["max_batch"]

    one_pass, chunked = limit(LAST), limit({**LAST, "prefill_chunk": 64})
    assert one_pass < chunked <= limit(phase="decode")
