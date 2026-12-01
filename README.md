# ECE201C Project 2: sliding-window attention in RAPID-LLM

Chenxing Wang and Yuyao Li. This is our fork of `gkarfakis19/Rapid-LLM`, branch `course`, started from commit
`ce9bfe7`.

Gemma 3 has 5 local layers for every global layer. A local layer attends to the last w = 1024 tokens; a
global layer attends to the whole context. The course branch refused such a model. This fork prices the
local layers in decode, in prefill and in memory, runs the required evaluation against dense attention,
and adds case studies on where the feature helps and where it stops.

- **This file**: how to set up, the one command that reproduces everything, and which output is on which
  slide of our presentation.
- [project2/README.md](project2/README.md): what we changed in the simulator, the checks, every case study
  and the assumptions.
- [project2/slides/SWA_Project2.pdf](project2/slides/SWA_Project2.pdf): the slides as presented
  (`.pptx` beside it).
- The original README of the course branch follows below, unchanged.

## Setup

Python 3.12, as in the course README. No GPU and no download are needed: the simulator is analytical, and
the inputs are the config files of this repository plus two small data files under
`project2/measurements/` (published numbers with their sources, and decode times we measured on our own
GPU).

```bash
git clone --branch course <URL of this fork> Rapid-LLM
cd Rapid-LLM
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r project2/requirements.txt pytest
```

`requirements.txt` is the course file (numpy, pandas, pyyaml, graphviz). `project2/requirements.txt` adds
matplotlib for the figures and python-pptx for the slides.

## Reproduce everything: one command

```bash
python reproduce.py
```

It runs the steps below in order, stops at the first one that fails, and prints a summary at the end.
The whole run takes about 65 minutes with the default 8 worker processes on a 16-thread laptop;
the case studies are most of it, about 55 minutes.

| Step | What it runs | Writes |
|---|---|---|
| `tests` | `python -m pytest -q` (70 pass; 2 tests that came with the branch are skipped because they need AstraSim) | nothing |
| `required` | `python project2/run_required_eval.py` | `project2/results/required_eval.md`, `.csv`, `.json` |
| `studies` | `python project2/make_hardware.py`, then `python project2/case_studies.py all` | `project2/results/cs_*.csv`, `breakdown.json`; `configs/hardware-config/project2/a100_*.yaml` |
| `validation` | `python project2/validate_published.py`, `python project2/validate_3070.py` | `validation_published.csv`, `validation_3070.csv`, `flash_fit.json`, `prefill_fitted_utilization.csv` |
| `diff` | `python project2/diff_stat.py` (needs git; skipped without it) | `diff_stat.json`, `simulator_changes.diff` |
| `figures` | `python project2/plots.py` | `project2/results/figures/fig_*.png` (14 figures) |
| `deck` | `python project2/slides/build_deck.py` | `project2/slides/SWA_Project2_generated.pptx`, the first draft of the slides (the presented deck is this draft edited by hand; see below) |

Useful options:

```bash
python reproduce.py --jobs 4                 # worker processes for the case studies (default 8)
python reproduce.py --only figures deck      # redo only some steps
python reproduce.py --skip tests             # everything but some steps
python reproduce.py --list                   # the steps, their commands and their outputs
```

The result files are committed, so a rerun overwrites them with the same content. The simulator is
deterministic: the script hashes every CSV, JSON and Markdown file under `project2/results/` before and
after, and ends with a line such as

```
Data files under project2/results: 22 identical to the copy that was there before the run, 0 changed, 0 new.
```

The committed result files were written with Python 3.12. With another Python version a few numbers can
differ in the last digit (the built-in `sum()` changed in 3.12), and the script then lists those files as
changed. Figures and the draft deck are redrawn; their bytes depend on the fonts of the machine, their
content does not. The presented deck (`project2/slides/SWA_Project2.pptx`, `.pdf`) is not regenerated: it
is the draft edited by hand, and its numbers and figures come from the files in the table below.

Any single config also runs with the course command:

```bash
python run_perf.py --hardware_config configs/hardware-config/course_project/a100_80GB_1gpu.yaml \
                   --model_config configs/model-config/project2/gemma_3_4b_swa_B16_S8192_O128.yaml
```

## The required evaluation

Gemma 3 4B (w = 1024, 5 local : 1 global) on one A100 80 GB, batch 16, prompt 8192. Dense is the same
model with every layer global. From `project2/results/required_eval.md`:

| | Output 128: dense | sliding window | Output 256: dense | sliding window |
|---|---|---|---|---|
| Time per output token | 18.22 ms | 11.64 ms | 18.28 ms | 11.65 ms |
| Prefill time | 5.81 s | 4.58 s | 5.81 s | 4.58 s |
| Peak memory | 88.24 GiB (does not fit) | 75.55 GiB | 88.24 GiB (does not fit) | 75.55 GiB |
| Largest batch that fits | 14 | 17 | 14 | 17 |

## Which output is on which slide

The deck we presented is `project2/slides/SWA_Project2.pptx` (`.pdf` beside it): a title slide and 10
content slides, numbered "n / 10" in the corner. We built a first draft with the `deck` step (it also had a
Q&A slide and 8 backup slides) and edited it by hand: text trimmed, the Q&A and backup slides removed.
Every number on a slide is read from the data files listed for it, and every figure is the PNG listed for
it. All files are under `project2/results/`; figures under `project2/results/figures/`.

| Slide | What it shows | Figure | Data files | Step |
|---|---|---|---|---|
| Title | Gemma 3 4B's 34 layers: 29 local, 5 global | drawn in the deck | none | - |
| 1 | Concept: the attention masks of a global and of a local layer, the KV cache each keeps, and the cost per layer (S against min(S, w)) | drawn in the deck | none | - |
| 2 | Gemma 3's 34 layers; why 5 local : 1 global (85% of the all-local KV saving); KV cache per sequence at 8K and 128K (4.0x and 6.5x smaller) | drawn in the deck | `cs_window.csv`, `cs_prompt.csv` | `studies` |
| 3 | Where the change enters RAPID-LLM; 8 files, +647 / -31 lines; 34 new tests | drawn in the deck | `diff_stat.json` | `diff`, `tests` |
| 4 | Decode and memory model; one layer at batch 16 (0.50 / 0.06 GiB, 0.30 / 0.07 ms); all 34 layers (17.0 to 4.3 GiB, 10.1 to 3.6 ms) | drawn in the deck | `breakdown.json` | `studies` |
| 5 | Prefill: the tiles a local layer computes (540 of 2,080 per head); 57 to 15 ms per layer, prefill attention 1.95 s to 0.72 s | drawn in the deck | `breakdown.json` | `studies` |
| 6 | Assumptions; model against published and measured numbers | `fig_checks.png` | `validation_published.csv`, `validation_3070.csv`, `flash_fit.json`, `prefill_fitted_utilization.csv` | `validation` |
| 7 | Required evaluation (the table above) and where the time goes | `fig_required.png`, `fig_breakdown.png` | `required_eval.json`, `breakdown.json`, `cs_common.csv` | `required`, `studies` |
| 8 | What limits the batch (14 / 17, 51 / 117, 65 / 232, 67 / 267); throughput against batch | `fig_memory.png`, `fig_batch.png` | `cs_memory.csv`, `cs_chunk.csv`, `cs_chunk_size.csv`, `cs_batch.csv` | `studies` |
| 9 | Prompt length; window size and local:global pattern | `fig_prompt.png`, `fig_window.png` | `cs_prompt.csv`, `cs_window.csv`, `breakdown.json`, `cs_chunk.csv` | `studies` |
| 10 | Hardware: one A100 resource changed at a time, and the H100; take-aways | `fig_design.png`, drawn larger on the slide with a fuller legend (same data) | `cs_design.csv`, `cs_hardware.csv`, `required_eval.json`, `cs_chunk.csv` | `studies` |

Each case study and what it found is described in [project2/README.md](project2/README.md), with the
same file names. Results that were on backup slides of the draft but are not on the presented slides: the
class-slide sweep (`cs_grid.csv`, `cs_grid_batch.csv`, `fig_grid.png`), the prefill chunk size
(`fig_chunk.png`), bigger models (`cs_models.csv`, `fig_models.png`), MiniMax Sparse Attention (`cs_msa.csv`,
`fig_msa.png`), the H100 in detail (`fig_hardware.png`) and the decode steps on our RTX 3070
(`fig_validation.png`).

## What is where

| Path | Contents |
|---|---|
| `reproduce.py` | The one-shot script |
| `config.py`, `inference_timing.py`, `train_timing.py`, `memory_estimation.py`, `simulate_inference_graph.py`, `llm_util.py`, `extended_timing.py`, `base_timing.py` | The 8 simulator files we changed (+647 / -31 lines; `project2/results/simulator_changes.diff`) |
| `tests/test_sliding_window.py` | 34 tests of the new code |
| `project2/` | Runner, required evaluation, case studies, checks, figures, slides, results |
| `configs/model-config/project2/` | Model configs of the required evaluation |
| `configs/hardware-config/project2/` | Our own hardware files for case studies. The shared course configs are not edited |

Tested from a fresh copy of this repository in a new virtual environment with Python 3.12 on Windows 11.
The repository's CI runs the unit tests on Ubuntu.

---

# RAPID-LLM (course branch)

RAPID-LLM estimates how long a large language model takes to run on given hardware, and how much
GPU memory it needs. It does not run the model. It turns the model shape (layers, hidden size,
heads, experts) into matrix multiplications and other operations, prices each one from the GPU's
compute rate and memory bandwidth, adds communication time when several GPUs work together, and
adds everything up.

This course branch runs on the analytical backend. This file covers setup, running a config and
how RAPID-LLM prices a decode step. For the course projects, read
[COURSE_README.md](COURSE_README.md): the helpers we added and where to start in the code.

## Setup (Python 3.12)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt pytest
pytest -q                           # should pass
```

## Running one config

```bash
python run_perf.py --hardware_config configs/hardware-config/course_project/a100_80GB_1gpu.yaml \
                   --model_config configs/model-config/course_project/Llama3.1-8B_inf.yaml
```

Results go to `output/LLM/`: `LLM_inference_results.txt` repeats the summary, and
`memory-summary/memory_capacity_comparison.txt` gives the prefill, decode and maximum peak memory
per GPU. The lines that matter on screen:

```
[decode] sample step 0: seq_len=1025, time=0.0121s
[decode] sample step 1023: seq_len=2048, time=0.0122s
[prefill] time: 0.0661s, [decode] time: 12.4618s, [total] time: 12.5279s
[kv-cache] prefill_store=0.1 GiB, decode_store=0.1 GiB, decode_fetch=192.0 GiB
LLM time to first token: 0.08s
Aggregate decode throughput tok/s (batch=1, replica_count=1): start=82.40, mid(token 512)=82.17, end=81.94
```

- `sample step`: one decode step (one new token for every sequence) at that context length.
- `prefill` processes the prompt once; `decode` generates all output tokens; time to first token
  is prefill plus the first decode step.
- `kv-cache`: key/value bytes written in prefill and decode and read in decode. `tok/s`: tokens
  per second over the whole batch at the start, middle and end of decoding.

## Configs

Put all your settings in the model config. The hardware configs are shared: do not edit them.

`configs/model-config/course_project/` holds the four project models, and
`configs/hardware-config/course_project/` the GPUs used in the course.

| Model config | What it is |
|---|---|
| `course_project/qwen3_30b_a3b_inf.yaml` | Qwen3-30B-A3B, mixture of experts (Project 1) |
| `course_project/gemma_3_4b_inf.yaml` | Gemma 3 4B text model with sliding window (Project 2) |
| `course_project/Llama3.1-8B_inf.yaml` | Llama-3.1-8B, dense (Project 3) |
| `course_project/mimo_7b_inf.yaml` | MiMo-7B base model, dense (Project 4) |
| `Llama3.1-70B_inf.yaml`, `Llama3.1-405B_inf.yaml` | larger dense Llama models |
| `DeepSeekV3_inf.yaml`, `GLM4.7_358B_inf.yaml` | large mixture-of-experts models |
| `minicpm3_4b_inf.yaml` | a small dense model with MLA attention |

| Hardware config | What it is |
|---|---|
| `course_project/a100_80GB_1gpu.yaml` | one A100 80 GB (all project evaluations) |
| `course_project/a100_80GB.yaml` | two A100 80 GB, tensor parallel (tp: 2) |
| `course_project/H100_SXM5_80GB.yaml` | one H100 SXM5 80 GB |
| `waferscale_20v100_80hbm.yaml` | 20 V100-class GPUs in one node, tensor parallel |

The Gemma file is refused until Project 2 is done; delete its `window:` block to run it as a dense
model. Units: in the YAML files `GB` means 2^30 bytes (as a bandwidth, 2^30 bytes per second);
latencies are in seconds.

## Changing the inputs

In the model YAML, under `model_param`: `global_batch_size` is the number of sequences served
together (B), `decode_len` the decode (output) tokens per sequence, and `seq_len` the prefill plus
decode tokens; to change only the output length, change both by the same amount. Under
`inference_param`, `sample_every: -1` (the default) prices only the first and last decode step;
`sample_every: N` also prices every Nth step.

Your own inputs (link bandwidth and latency, window size, block size, number of guesses, and so
on) go in a `project_param:` block in the model YAML; see H1 in [COURSE_README.md](COURSE_README.md).

## How a decode step is priced

1. `TimeCalculationLLMInference.calc_total_inference_time` (inference_timing.py) runs prefill
   and peak memory in `calc_time`, then decode in `calc_decode_time`, which hands over to
   `DecodeGraph.build_decode_graph` (simulate_inference_graph.py).
2. `build_decode_graph` picks the sampled steps (`_generate_sample_points`; by default only the
   first and last step), computes the GEMM shapes for the current context length
   (`llm_util.process_decode_gemm_shapes`, which calls `autoregressive_decoder_gemm`) and calls
   `_execute_decode_step`.
3. `_execute_decode_step` makes a fresh timing object and calls `prepare_decode_graphs`
   (inference_timing.py).
4. `prepare_decode_graphs` calls `_build_decode_transformer_results` for a dense layer and, for
   MoE models, an MoE layer. Each call returns a table of operations (`qkv_proj`, `attention`,
   `ffn1`, ...) and a `node_breakdown` holding the per-layer time `transformer_time_f` and the
   output-head time `linear_softmax_f`.
5. `_prepare_execution_graphs` (train_timing.py) turns these into a graph of layers
   (simulate_train_graph.py), and `LLMExecutionDispatcher.run` (llm_execution.py) returns the
   step time.
6. `_integrate_decode_samples` joins the sampled steps with straight lines (trapezoid rule) to
   get the total decode time.

Peak memory: `calc_time` calls `MemoryEstimator.build_memory_data` (memory_estimation.py) for
weights, KV cache and activations, then `simulate_peak`, which replays the layer graph
(simulate_train_graph.py). Going over the GPU's memory prints a warning; it does not stop the run.
