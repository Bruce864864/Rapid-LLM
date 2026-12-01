# Project 2: sliding-window attention

ECE201C, Chenxing Wang and Yuyao Li. Built on the `course` branch of RAPID-LLM at commit `ce9bfe7`.

Setup, the one command that reproduces everything (`python reproduce.py`) and the map from every slide
of our presentation to its output files are in the [README at the top of the repository](../README.md).
This file is the technical description: the required evaluation, what was added to the simulator, the
checks, every case study and the assumptions.

Gemma 3 has 5 local layers for every global layer. A local layer attends to the last
w = 1024 tokens, itself included; a global layer attends to the whole context. The course
branch refused such a model. This copy prices the local layers in decode, in prefill and in
memory, and leaves the global layers as they were.

Two handouts apply. The final one (`PROJECTS.md`) fixes the code base, the configs and one
required evaluation; where they differ it wins. The preliminary one (project options, v10) also
asks for a sweep, a validation against published data, hardware case studies and a stretch
comparison with MiniMax Sparse Attention. Those are done here as case studies on the same branch.
The table in "Coverage of the two handouts" says where each item is.

The two suggested readings shaped the model. The memory rule (a local layer keeps exactly w
tokens) is the rolling buffer cache of Mistral 7B. Its "pre-fill and chunking" is the basis of
the case study on prefill in chunks, which shows what the smaller cache is worth once prefill no
longer holds whole-prompt buffers. Both papers also supply numbers the model is checked against.

## Required evaluation

Gemma 3 4B (`w = 1024`, 5 local : 1 global) on one A100 80 GB
(`configs/hardware-config/course_project/a100_80GB_1gpu.yaml`, not edited), batch 16, prompt 8192.
Dense is the same model with every layer global.

| Output 128 | Dense | Sliding window | Ratio |
|---|---|---|---|
| Time per output token | 18.22 ms | 11.64 ms | 0.64 |
| Prefill time | 5.81 s | 4.58 s | 0.79 |
| Peak memory | 88.24 GiB (does not fit) | 75.55 GiB (fits) | 0.86 |
| Largest batch that fits | 14 | 17 | |

| Output 256 | Dense | Sliding window | Ratio |
|---|---|---|---|
| Time per output token | 18.28 ms | 11.65 ms | 0.64 |
| Prefill time | 5.81 s | 4.58 s | 0.79 |
| Peak memory | 88.24 GiB (does not fit) | 75.55 GiB (fits) | 0.86 |
| Largest batch that fits | 14 | 17 | |

Time per output token is the time of one decode step for the whole batch, averaged over the
output (decode time / output tokens). The dense numbers are exactly what the unmodified
branch prints. RAPID-LLM only warns when a run exceeds the GPU's memory, so the dense times at
batch 16 describe a run that would not fit. At batch 14, the largest batch at which both fit, the
step is 17.05 ms dense and 11.30 ms with the window, and prefill 5.08 s and 4.00 s
(`results/cs_common.csv`). The largest batch is a modeled limit, and a tight one with the window:
batch 17 peaks at 79.83 GiB, 0.17 GiB below the card's 80 GiB (dense at batch 14: 78.12 GiB).

```bash
pip install -r requirements.txt pytest
pytest -q                                   # 70 passed, 2 skipped (the 2 need AstraSim)
python project2/run_required_eval.py        # the two tables above, in project2/results/required_eval.md
```

(`python reproduce.py` runs these and everything below in one go.)

The four model configs are in `configs/model-config/project2/`. They are the course Gemma file
with `global_batch_size`, `seq_len` and `decode_len` set; the dense ones also set
`local_global_interval: 1`. Any of them runs with the usual command:

```bash
python run_perf.py --hardware_config configs/hardware-config/course_project/a100_80GB_1gpu.yaml \
                   --model_config configs/model-config/project2/gemma_3_4b_swa_B16_S8192_O128.yaml
```

Why the numbers look like this, at batch 16 and prompt 8192:

- **Decode.** Attention is 10.1 ms of the 18.1 ms dense step. A global layer spends 0.30 ms reading
  8193 cached tokens per sequence, a local layer 0.07 ms reading 1024; 29 of 34 layers are local.
  The other 8.1 ms (mostly reading the weights once per step) does not change.
- **Prefill.** Attention is 1.95 s of 5.81 s. The band has 540 FlashAttention tiles per head where
  the triangle has 2,080, so a local layer takes 15 ms instead of 57 ms. Projections, feed-forward
  layers and the output head are unchanged.
- **Memory.** The KV cache goes from 17.0 to 4.3 GiB. RAPID-LLM's prefill also holds the logits of
  every prompt token (16 x 8192 x 262,208 x 2 bytes = 64 GiB), which sets the peak in both cases,
  so the largest batch moves only from 14 to 17. Case study 3 takes the prefill buffers away one
  at a time: 51 to 117 with logits for the last token only, 65 to 232 when prefill also runs in
  chunks of 1024 tokens.

## What was added

Every setting is in the model YAML. The window uses the schema the branch already parses
(`model_param.attention.window`), and timing and memory go through the two helpers provided for
this project.

| File | Change |
|---|---|
| `config.py` | `AttentionWindowConfig.is_global_layer` / `local_layer_mask` (the layer rule from its docstring). The refusal in `validate_model_config` now applies only where nothing prices a window: training runs, MLA attention, a non-analytical backend. |
| `inference_timing.py` | The sliding-window section at the top of `TimeCalculationLLMInference`. `_window_decode_blocks` prices a local layer as the decode block at a context of `min(context, w)`; `_window_prefill_blocks` prices it with attention restricted to the band. Both return helper H4's `block_timings_by_kind` and `layer_block_kinds`, passed where `prepare_decode_graphs` and `calc_time` call `_prepare_execution_graphs`. `kv_cache_tokens_by_layer` gives the tokens each layer keeps. The printed KV summary and the result dict report per-layer KV. Case study: `prefill_chunk_passes` and `chunked_prefill` run prefill in passes, each priced by a calculator of its own. |
| `train_timing.py` | `flash_attention_kernel_forward(..., attention_window)` counts only the tiles of the band; `compute_all_gemm_and_node_times(..., attention_window)` passes it on. Case study: `attention_offset` prices a pass that starts after cached tokens (the tiles of its own rows, plus one read of the cached K/V). |
| `llm_util.py` | `key_len` in `multihead_decoder_gemm` / `process_gemm_shapes`: without FlashAttention a local layer's attention GEMMs cover prompt x w keys. The memory-only estimate takes the peak of a chunked prefill from the same passes. |
| `memory_estimation.py` | `build_memory_data` returns helper H3's `kv_cache_bytes_by_layer` when a window binds: `min(context, w)` tokens for a local layer. |
| `simulate_inference_graph.py` | `_generate_sample_points` also prices the step where the context reaches w (the step time bends there). `sample_every: 1` no longer lists step 0 twice. |
| `extended_timing.py` | `_select_gemm_kernel` is memoised. It is a pure function, and the local-layer prefill block re-prices the same non-attention GEMMs as the global one. No number changes. |
| `base_timing.py` | `get_gemm_time(..., flash_util)`: optional utilization for FlashAttention tiles, used by one case-study switch. The default is the branch's 25%. |

Eight simulator files, +647 / -31 lines (`python project2/diff_stat.py`, which asks git for the
difference to the course commit); the full diff is in `project2/results/simulator_changes.diff`. About 350 of
those lines are the sliding window itself; the rest are the four case-study switches below.
With no window block, with `local_global_interval: 1`, or while the window still covers the
whole context, every time and memory number is the dense one, bit for bit (the tests check this).
One reported count is not: `kv_fetch_gib`, the K/V read over all decode steps. It counts a local
layer step by step (contexts prompt + 1 to prompt + output) but keeps RAPID-LLM's own count for a
global layer, output x (2 x prompt + output) / 2 tokens, which is output / 2 tokens lower. So while
the window does not bind, the window model reports output / 2 tokens more per local layer than
dense (0.11 GiB more than 85 GiB at batch 16, prompt 256). It is a column of the result CSVs, but it
is on no slide and enters no time.

For MoE models a local layer keeps its own feed-forward kind (`local` or `local_moe`).

### Case-study switches

Four switches are read from `project_param` (helper H1). All are off unless the model YAML sets
them, and the required evaluation uses none of them.

| `project_param` key | What it does | Used in |
|---|---|---|
| `prefill_logits: last` | The output head runs on the last prompt token only, as a serving engine needs. Default `all` is RAPID-LLM's prefill. | Memory and batch studies |
| `prefill_chunk: 1024` | Prefill runs in passes of that many prompt tokens (Mistral 7B, "pre-fill and chunking"). Each pass is RAPID-LLM's own prefill of one chunk whose attention also covers the cached tokens: all of them for a global layer, the last w for a local one. Without the key, or with a chunk that covers the prompt, prefill is the single pass. FlashAttention with mha / gqa only. | Memory, batch and chunk studies |
| `flash_utilization`, `flash_utilization_band` | Utilization of FlashAttention tiles (triangle, band) instead of the fixed 25%. | Published-number check of prefill |
| `msa: {block_size, top_k, index_dim, layers}` | MiniMax Sparse Attention on the layers that are not local (`layers: global`) or on every layer (`all`). | Stretch study |

## Checks

`tests/test_sliding_window.py` (34 tests) compares the simulator with things that can be worked
out by hand:

- the layer rule (layers 5, 11, 17, 23, 29 of 34 are global);
- the dense limit: a window that does not bind gives bit-identical prefill time, decode samples
  and memory peaks (the preliminary handout's own check);
- prefill: the kernel's tile count against a brute-force count over every (query, key) pair, and a
  local block that differs from a global one in the attention operation only;
- decode: step time = dense - (local layers) x (block at the context - block at w);
- memory: the per-layer KV list, and peaks that drop by exactly the KV the local layers no longer
  keep;
- decode sampling: with prompt 960 and w = 1024 the step time grows 34 / 5 times faster before
  the context reaches w than after, and three samples integrate as well as nine;
- the largest batch: the reported batch fits and the next one does not;
- each switch is off by default and changes only what it says; MSA keeps the whole KV cache, adds
  its index keys and reads its budget;
- prefill in chunks: a pass costs the tiles of its own rows plus one read of the cached K/V (against
  a brute-force tile count); chunks that are whole tiles add up to exactly the tiles of the single
  pass; the prefill time is the sum of its passes, with the output head once at the end; the peak is
  the cache up to the last token plus one chunk of activations; decode does not change.

### Published numbers

`python project2/validate_published.py` (`results/validation_published.csv`; the points and
their sources are in `measurements/published_points.csv`).

| Source | Quantity | Published | This model |
|---|---|---|---|
| Preliminary handout | KV cache per request at 128K, dense / window | 17.0 / 2.61 GiB | 17.0 / 2.61 GiB |
| Preliminary handout | Batch that fits in 65 GiB of KV at 128K | 3 / 24 | 3 / 24 |
| Gemma 3 report, Table 3 | KV cache at a context of 32,768, 4B model (12.7 - 8.0 GB) | 4.7 GB | 4.56 GB with every layer at full length (-3%) |
| Gemma 3 report, Table 3 | The same for the 12B / 27B models | 14.9 / 18.7 GB | 12.9 / 16.6 GB (-14% / -11%) |
| Gemma 3 report, Fig. 5 | KV cache with 1 global layer in 4 (w = 1024) over global only, at 32K | below 0.25 (15% against 60%) | 0.255 |
| Mistral 7B | Rolling buffer cache at 32K, W = 4096: how much less cache | 8x | 8.0x |
| Mistral 7B | Attention speedup of the window at 16K, W = 4096 | 2x | 2.2x at 25% utilization, 1.5x with the fitted utilization |
| MoA paper, vLLM on an A100 | Vicuna-7B dense decode tokens/s at 4K / 8K / 16K | 629 / 323 / 146 | 610 / 330 / 174 (-3% / +2% / +20%) |
| FlashMask, A100 | Causal attention kernel at 8K / 32K / 128K tokens | 39 / 153 / 631 ms | 115 / 453 / 1806 ms (2.9x slower) |
| FlashMask, A100 | Sliding-window kernel, same lengths | 8.8 / 28.5 / 106 ms | 17 / 58 / 222 ms (2.0x slower) |
| MSA paper | Decode attention speedup at 1M tokens | 7.6x | 8.3x |

Memory and decode agree with published numbers. Prefill attention does not: RAPID-LLM prices
FlashAttention tiles at a fixed 25% utilization, which is about 3x slower than the measured A100
kernel. Fitting the utilization on the 32K pair alone gives 0.74 for the triangle and 0.51 for the
band, and then the 8K and 128K pairs, which the fit has not seen, are within 5%. With the fitted
values (`project_param`), prefill at the required point is 4.52 s dense and 4.17 s with the
window: 0.92 of dense instead of 0.79. At 128K it is 0.39 instead of 0.26. So the prefill gain
depends on this one assumption; decode time and memory do not use FlashAttention. The required
evaluation keeps the 25%, as the dense baseline does. Mistral 7B's own figure sits between the
two: it reports a 2x faster attention at 16K with W = 4096, where the tile count gives 2.2x at
equal utilization and 1.5x with the fitted values.

Two notes on the Gemma 3 report. Its Table 3 counts a full-length cache on every layer: the
4.7 GB of the 4B model is what 34 layers x 32,768 tokens cost in 16 bits, and with the window
the same model would hold 0.79 GB. So whether the saving is real depends on the inference engine.
(The report does not say what else the larger models' +KV column holds; ours is 11 to 14% lower
there.) Its Fig. 5 uses a 2B ablation model, so the share of the weights it quotes (60%) does not
transfer to the 4B model; the ratio of the two caches does, since it depends on the layer pattern
alone. The report does not give that model's depth; 26 layers are assumed.

### Our own GPU

`python project2/validate_3070.py` compares decode steps with measurements on our RTX 3070 Laptop
GPU (`project2/measurements/`): a Gemma-3-1B-shaped decoder with w = 512, 32 points across context
length and batch. The hardware file for it (`configs/hardware-config/project2/rtx3070_laptop.yaml`,
our own, used for this check only) was fitted to three micro-benchmarks and to no decode time.
Mean error is 10% for dense and 7% for the sliding window, the model being low by a roughly
constant amount. The time the window saves at batch 1 is 0.49 / 1.00 / 2.03 ms measured against
0.49 / 1.02 / 2.07 ms modeled at contexts of 8K / 16K / 32K. The worst points are at batch 2
(up to -29%): at a context of 8K the measured dense step is 2.2 ms slower than at batch 1, the
modeled one 0.6 ms.

Measuring again needs PyTorch with CUDA and a CUDA GPU (we used torch 2.13.0+cu126; see
`measurements/rtx3070_env.json`): `python project2/measurements/gemma3_bench.py decode` writes
`project2/results/bench3070_decode.csv`, which `validate_3070.py` uses once it replaces
`measurements/rtx3070_decode.csv`. `reproduce.py` does not measure; it compares with the saved
measurements.

## Case studies

`python project2/make_hardware.py; python project2/case_studies.py all` writes
`project2/results/cs_*.csv` and `breakdown.json`; `python project2/plots.py` draws
`project2/results/figures/` (it needs matplotlib: `pip install -r project2/requirements.txt`).
The studies take about 55 minutes on 8 processes. Gemma 3 4B on the A100, output 128, unless stated. One study alone:
`python project2/case_studies.py prompt` (the names are listed by `--help`).

1. **Prompt length** (`cs_prompt.csv`). Nothing changes up to a prompt of 1024. Prefill gains the
   most because attention grows with the square of the prompt: 0.79 of dense at 8K, 0.47 at 32K,
   0.26 at 128K (34.5 s to 8.8 s at batch 1). The decode step at batch 1 is mostly the weight read:
   0.96 at 8K, 0.58 at 128K. At batch 16 the KV read dominates sooner: 0.92 at 2K, 0.64 at 8K.
2. **Window size and pattern** (`cs_window.csv`). At batch 16 and prompt 8192, shrinking the window
   from 1024 to 128 only moves the step from 11.6 to 10.8 ms: the 5 global layers still read the
   whole context and the weights are read every step. The pattern matters more: 14.4 ms (1:1),
   11.6 ms (5:1), 11.0 ms (11:1), 10.5 ms (all local) at w = 1024.
3. **What limits the batch** (`cs_memory.csv`, `cs_chunk.csv`). The largest batch depends on what
   prefill is allowed to hold. Each step below removes one transient of the step before. At prompt
   8192, dense / window:
   - 14 / 17 under RAPID-LLM's prefill: one pass, logits for every prompt token (4 GiB per sequence);
   - 51 / 117 with logits for the last token only: the activations of the whole prompt are left;
   - 65 / 232 when prefill also runs in chunks of 1024 tokens: one chunk of activations is left;
   - 67 / 267 for the decode phase alone: weights, KV cache and one token of activations.

   At 32K the four pairs are 3 / 4, 12 / 33, 16 / 93 and 17 / 98; at 128K 0 / 1, 3 / 8, 4 / 27 and
   4 / 27. The preliminary handout's 3 to 24 at 128K is the last case with 65 GiB for KV instead of
   all 80. Only once the prefill buffers are gone does the 4x smaller cache show in the batch.
4. **Prefill in chunks** (`cs_chunk.csv`, `cs_chunk_size.csv`; `project_param.prefill_chunk`). At
   batch 16 and prompt 8192 with last-token logits, chunks of 1024 tokens take the peak from 29.9 to
   24.9 GiB dense and from 17.2 to 12.2 GiB with the window, for 1.6% more prefill time (5.07 to
   5.15 s and 3.84 to 3.90 s). Every pass pays the kernel launches and the weight read once more
   and reads the cached K/V again, so small chunks cost more: +3% at 512, +7% at 256, +13% at 128
   tokens per pass. They buy less and less: the window's largest batch is 117, 163, 203, 232, 249,
   259, 264 for chunks of 8192 (one pass), 4096, 2048, 1024, 512, 256, 128. Dense gains little (51
   to 65) because its cache is the bill either way. At batch 1 a pass is a larger share of the
   work: at 128K, chunks of 1024 cost 4% dense and 11% with the window. A local layer is assumed to
   hold exactly w tokens once a pass is done (the rolling buffer); an engine that reserves window
   plus chunk slots for every local layer keeps less of the gain.
5. **Where more batch stops raising tokens/s** (`cs_batch.csv`, `cs_chunk.csv`). A decode step costs
   a fixed part plus a part per sequence: 8.9 + 0.58 ms x batch dense, 8.9 + 0.17 ms x batch with
   the window (the line through batch 1 and 2). Throughput therefore approaches 1,721 against 5,874
   tokens/s, the asymptote of that line, and is at half of it by batch 15 and 52. The line is
   extrapolated: RAPID-LLM's own step stays within 0.4% of it up to batch 117, but at batch 232 and
   267 the window's throughput is 6.5% and 7.4% below it, so 5,874 is an upper bound. Dense is at 81%
   of its ceiling at batch 65. At the largest batch that
   fits: 821 against 1,441 tokens/s under RAPID-LLM's prefill (batch 14 and 17), 1,324 against
   4,073 with last-token logits (batch 51 and 117), and 1,393 against 4,481 with prefill in chunks
   (batch 65 and 232). The price of the largest batch is latency: at batch 232 a step takes 51.8 ms
   and prefilling the whole batch 55.7 s (dense at batch 65: 46.7 ms and 20.8 s).
6. **Hardware** (`cs_hardware.csv`). On the course H100 config the step is 0.70 of dense instead of
   0.64 and prefill 0.84 instead of 0.79. Capacity is the same 80 GiB, so the batch limits (14 and
   17) do not move.
7. **Which hardware resource** (`cs_design.csv`; the A100 file with one line changed, written by
   `make_hardware.py` to `configs/hardware-config/project2/`). Memory bandwidth: the decode step
   follows it, and the window's lead narrows as memory gets faster (0.64 of dense, 0.73 at twice the
   bandwidth, 0.82 at four times). Compute: only prefill moves; the decode step at batch 16 is the
   same from half to four times the compute rate. Memory size: with the window a 24 GB card holds
   61 sequences of 8K in the decode phase, about what dense holds on 80 GB (67).
8. **Models** (`cs_models.csv`). Gemma 3 12B and 27B (shapes from their Hugging Face configs), batch
   4, prompt 8192: the step is 0.82 and 0.86 of dense (4B: 0.85), and the largest batch goes from 8
   to 12 and from 3 to 5. The 27B model at batch 4 needs 81.8 GiB dense and 70.4 GiB with the
   window. Llama-3.1-8B given the same window: 0.89, and 21 to 29.
9. **The preliminary handout's sweep** (`cs_grid.csv`, `cs_grid_batch.csv`). Prompt 8K / 32K / 128K,
   window 512 / 1K / 4K, local:global 1:1 / 5:1 / all local, batch up to the largest that fits, with
   prefill time and time per token at batch 1, three batch limits (RAPID-LLM's prefill, last-token
   logits, decode phase), tokens/s at each and the throughput ceiling. For Gemma 3's setting the
   decode throughput at the decode-phase limit is 4,545 against 1,401 tokens/s at 8K, 1,992 against
   365 at 32K and 587 against 91 at 128K; with prefill in chunks of 1024 (`cs_chunk.csv`) it is
   4,481 against 1,393, 1,975 against 360 and 587 against 91: 3.2x, 5.5x and 6.5x.
10. **Stretch: MiniMax Sparse Attention** (`cs_msa.csv`). MSA reads 16 blocks of 128 tokens per
   query, chosen with a 128-wide index key per token; it keeps the whole KV cache. At 128K and
   batch 1 the step is 17.7 ms dense, 10.3 ms with the window, 9.9 ms with MSA on every layer and
   9.2 ms with MSA on the window model's 5 global layers. MSA alone holds 18.1 GiB per sequence
   (the window: 2.6), so its largest batch stays at dense's (4 in the decode phase, against 27
   with the window and 26 with both). Prefill at 128K is 34.5 s dense, 8.8 s with the window, 8.7 s
   with MSA and 5.0 s with both. Against the MSA paper at 1M tokens the modeled decode attention
   speedup is 8.3x (measured: 7.6x); the modeled prefill speedup of 28x matches the paper's FLOP
   count (28.4x), while its measured time gains 14.2x.

## Coverage of the two handouts

| Item | Where |
|---|---|
| Final: course branch, helpers H1 / H3 / H4, settings in the model config, hardware configs not edited | "What was added" |
| Final: required evaluation (batch 16, prompt 8192, output 128 and 256; four metrics against dense) | "Required evaluation", `results/required_eval.md` |
| Final: case studies on hardware, model, batch size and sequence length; where it helps, where it stops, why | Case studies 1 to 8 |
| Final: "think outside the box"; preliminary: read the background papers to decide the approach | Case studies 3 and 4 (prefill in chunks, from Mistral 7B); the published-number checks from both readings |
| Preliminary: config, decode, prefill, memory per layer; no new kernel, no training | "What was added" |
| Preliminary: a window that covers the context, or every layer global, reproduces dense exactly | Tests (dense limit) |
| Preliminary: prompt 8K / 32K / 128K, window 512 / 1K / 4K, 1:1 / 5:1 / all local, batch up to the largest that fits; time per token, prefill time, largest batch, tokens/s | Case study 9 |
| Preliminary: where more batch stops raising tokens/s | Case study 5 |
| Preliminary: stretch, MiniMax Sparse Attention | Case study 10 |
| Preliminary: validate against published data | "Published numbers", "Our own GPU" |
| Preliminary: hardware design impact | Case studies 6 and 7 |
| Preliminary: timing only, long-range quality is not modeled | "Assumptions and limits" |

The one place the two differ in numbers is the largest batch. The preliminary handout sizes the
batch by the KV cache alone (3 to 24 at 128K). The final handout runs the course branch as it is,
whose prefill holds logits for every prompt token (14 to 17 at 8K). The required evaluation
follows the final handout; case study 3 shows both.

## Assumptions and limits

- Kept from RAPID-LLM: the whole batch is prefilled in one pass, the output head runs on every
  prompt token, FlashAttention tiles run at 25% utilization, and decode joins the priced steps with
  straight lines. A tile cut by the band edge counts in full, like a tile cut by the diagonal.
- A local layer holds exactly `min(context, w)` tokens of K/V. During prefill its full K/V exists
  only as that layer's activation, which RAPID-LLM already counts as a transient.
- The window includes the query token: query q sees keys q - w + 1 to q, as in the Hugging Face
  Gemma 3 mask.
- Prefill in chunks is a case study, not part of the required evaluation. It assumes the ideal
  rolling buffer and a static batch that is prefilled together; requests that arrive over time
  (continuous batching) are not modeled. The chunk does not change decode.
- An MSA layer is priced as a band as wide as its budget plus its index (scan in decode, tile-wise
  scoring and a top-k pass in prefill). Which blocks are picked is not modeled. The decode step where
  the context reaches the budget is not priced on its own (the one where it reaches w is); in two
  checks where the output crosses the budget this put the time per token 0.14% and 0.28% low. None of
  our MSA runs crosses it.
- Timing and memory only: what a window or MSA costs in long-range quality is not modeled.
- Energy is still computed from the dense block template: for a model with local or MSA layers, the
  energy that `run_perf.py` prints is the dense model's (equal to the last digit), so it is not a
  result of this project.
- With local layers, the `prefill_store` that `run_perf.py` prints is the K/V kept after prefill
  (`min(prompt, w)` tokens for a local layer), not all the K/V written during prefill.
- The real-GPU check covers decode only.

## Slides

The deck we presented is `project2/slides/SWA_Project2.pptx` (`.pdf` beside it): a title slide and 10
content slides (2 on the concept, 4 on the changes to RAPID-LLM and their assumptions, 4 on results).
`python project2/slides/build_deck.py` builds its first draft, `SWA_Project2_generated.pptx`, from the
files in `project2/results/` (with a Q&A slide and 8 backup slides; `--pdf` also exports a PDF with
PowerPoint or LibreOffice). We then edited the draft by hand. The diagrams are native PowerPoint shapes;
the charts are the PNG files of `project2/plots.py`, drawn at the size they have on the slide (the
hardware chart of the last slide is `fig_design.png` drawn larger). Blue stands for the sliding window
and local layers, gold for dense attention and global layers, in the diagrams and in every figure.

## Files

| Path | Contents |
|---|---|
| `reproduce.py` (repository root) | Runs everything below in one go |
| `project2/swa.py` | In-process runner: `model_dict`, `run`, `decode_only`, `peak_memory`, `max_batch` |
| `project2/run_required_eval.py` | The required evaluation |
| `project2/case_studies.py`, `project2/make_hardware.py`, `project2/plots.py` | Case studies, their hardware files, figures |
| `project2/validate_published.py`, `project2/validate_3070.py`, `project2/measurements/` | Checks against published numbers and against our RTX 3070 measurements, with the data and the benchmark script |
| `project2/diff_stat.py`, `project2/results/simulator_changes.diff` | Lines changed against the course commit, and the diff itself |
| `project2/slides/` | `build_deck.py` and `deckkit.py` (the first draft of the slides), the deck as presented (`SWA_Project2.pptx`, `.pdf`), the logo |
| `project2/requirements.txt` | matplotlib and python-pptx, for the figures and the slides |
| `project2/results/` | Every number quoted above; `figures/` holds the 14 figures of the slides |
| `configs/model-config/project2/` | Model configs of the required evaluation |
| `configs/hardware-config/project2/` | Our own hardware files (case studies only): the RTX 3070 and the A100 with one resource changed |
| `tests/test_sliding_window.py` | The 34 tests |
