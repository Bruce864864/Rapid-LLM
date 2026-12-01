# Project 2: required evaluation

Gemma 3 4B on one A100 80 GB (`configs/hardware-config/course_project/a100_80GB_1gpu.yaml`), batch 16, prompt 8192.
Dense = the same model with every layer global. Ratio = sliding window / dense.

## Output 128 tokens

| Metric | Dense | Sliding window | Ratio |
|---|---|---|---|
| Time per output token (ms) | 18.216 | 11.644 | 0.639 |
| Prefill time (s) | 5.806 | 4.578 | 0.788 |
| Peak memory (GiB) | 88.24 | 75.55 | 0.856 |
| Fits in 80 GiB at batch 16 | over by 8.24 GiB | fits | - |
| Largest batch that fits | 14 | 17 | 1.214 |
| Decode time, all output tokens (s) | 2.332 | 1.490 | 0.639 |
| Time to first token (s) | 5.824 | 4.589 | 0.788 |
| Decode throughput (tokens/s, whole batch) | 878.4 | 1374.1 | 1.564 |
| Peak memory during prefill (GiB) | 88.24 | 75.55 | 0.856 |
| Peak memory during decode (GiB) | 24.50 | 11.59 | 0.473 |
| KV cache held at the end (GiB) | 17.27 | 4.35 | 0.252 |
| Memory per extra sequence near the limit (GiB) | 5.063 | 4.271 | 0.843 |

## Output 256 tokens

| Metric | Dense | Sliding window | Ratio |
|---|---|---|---|
| Time per output token (ms) | 18.284 | 11.654 | 0.637 |
| Prefill time (s) | 5.806 | 4.578 | 0.788 |
| Peak memory (GiB) | 88.24 | 75.55 | 0.856 |
| Fits in 80 GiB at batch 16 | over by 8.24 GiB | fits | - |
| Largest batch that fits | 14 | 17 | 1.214 |
| Decode time, all output tokens (s) | 4.681 | 2.984 | 0.637 |
| Time to first token (s) | 5.824 | 4.589 | 0.788 |
| Decode throughput (tokens/s, whole batch) | 875.1 | 1372.9 | 1.569 |
| Peak memory during prefill (GiB) | 88.24 | 75.55 | 0.856 |
| Peak memory during decode (GiB) | 24.77 | 11.63 | 0.469 |
| KV cache held at the end (GiB) | 17.53 | 4.39 | 0.250 |
| Memory per extra sequence near the limit (GiB) | 5.063 | 4.271 | 0.843 |
