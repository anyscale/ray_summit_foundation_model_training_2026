# Catalog enrichment: optimization report

Pipeline: parquet -> download image -> decode -> Qwen3-VL-2B-Instruct (vLLM) -> JSON -> parquet.
Every number below comes from a run in `runs/<name>/` (`metrics.json`, `stats.txt`); `python compare.py` prints them.

## Result

| | Baseline | Final (`v4-compact-json-2000`) |
|---|---|---|
| Rows/s, end to end (`metrics.json`, includes ~2.5 min model startup) | 0.81 (300 rows) | **6.96** (2,000 rows) |
| Rows/s, steady state (GPU stage, after startup) | 1.9 (1 T4) | **~11–15** (3 T4s; ~4–5 per T4) |
| GPU utilization (nvidia-smi mean over the whole run, startup included) | 50.7% (1 GPU) | 57.4% (3 GPUs), KV cache 97–99% full in steady state |
| schema_ok | **65.0%** | **100.0%** |

Steady-state rates come from the vLLM stage's progress lines in the run logs. The baseline figure is
its `Enricher` operator: 300 rows in 161 s (`runs/baseline/stats.txt`). At 300 rows, every version spends most
of its wall time loading the model, so the 2,000-row runs are the ones to compare.

### Head to head on 5,000 rows

| | `baseline-5000` | `v4-5000` |
|---|---|---|
| Wall time | 2,806 s (47 min) | **510 s (8.5 min)** |
| Rows/s end to end | 1.78 | **9.81 (5.5×)** |
| Rows/s steady state | 1.86 (Enricher: 5,000 rows in 2,686 s) | **~13.3 (~7×)** |
| Rows/s per GPU, steady state | 1.86 | ~4.4 (~2.4×) |
| GPUs used / utilization | 1 / 85.7% | 3 / 71.5% |
| schema_ok | 65.8% | **100.0%** |

- **The original pipeline can't finish 5,000 rows as written.** All rows sit in one block, so one task runs
  for ~45 minutes without output, and Ray Data's 1,800 s no-progress watchdog stopped it. The comparison copy
  (`pipeline_baseline.py`, the original code from git) turns only that watchdog off. At 38M rows the same
  design would be a single task running for months.
- **nvidia-smi utilization isn't a throughput measure.** The baseline reads 85.7% "busy" while doing 2.4× less
  work per GPU: running 8 prompts at a time keeps a kernel on the GPU but doesn't use it well. Compare rows/s.

All runs:

```
run                   rows  wall_s  rows_per_s  gpus_used  gpu_util_pct  schema_ok_pct
baseline              300   369.0   0.81        1          50.7          65.0
v1-raydatallm-3gpu    300   220.3   1.36        1          48.7          100.0
v2-fixed-3gpu         300   178.7   1.68        3          36.9          100.0
v2-fixed-3gpu-2000    2000  311.2   6.43        3          59.5          99.9
v3-strict-json-2000   2000  336.1   5.95        3          56.7          99.2
v4-compact-json-2000  2000  287.2   6.96        3          57.4          100.0
v4-5000               5000  509.9   9.81        3          71.5          100.0
baseline-5000         5000  2806.5  1.78        1          85.7          65.8
```

## What was wrong (measured)

1. **Everything ran in one actor, in sequence.** The baseline put download, decode and inference in one
   `map_batches` class, on one block of 300 rows. `stats.txt`: one task, 161 s wall, only 8.5 s of CPU. The actor
   fetched images one at a time with `requests.get`, then sent the GPU 8 prompts per `llm.chat` call, so the
   GPU waited on the network and then ran small batches (50.7% utilization).
2. **35% of records broke the schema.** All 105 failures were valid JSON with 3 `search_tags` instead of 5
   (104) or 4 attributes (1). A prompt alone doesn't enforce counts.
3. **The CPU cap and the single replica.** `resource_limits = (cpu=10, gpu=1)` and `concurrency=1` pinned the
   job to one GPU, whatever the cluster had.

## What I changed, and the run that proves each change

| Change | Why | Proven by |
|---|---|---|
| Split into stages: `read_parquet` -> `repartition(64 rows/block)` -> `with_column(download("image_url"))` -> `preprocess` (decode, build messages) -> `ray.data.llm` processor -> `postprocess` | Each stage scales on its own: downloads are threaded and spread across blocks (300 images in 9 s, `v2-fixed-3gpu`), CPU work overlaps GPU work | v1, v2 |
| `ray.data.llm` `vLLMEngineProcessorConfig` + `build_processor` (skill template `llm_batch_inference_vision_pipeline`) | Continuous batching with 256 requests in flight per replica instead of 8-prompt `llm.chat` calls; chat template and tokenization run as their own CPU stages | v1: vLLM stage 4 rows/s on 1 T4 vs 1.9 baseline |
| JSON-schema guided decoding (`structured_outputs` with `minItems`/`maxItems` = 3 and 5) | Forces exactly 3 attributes and 5 search tags | v1: 65% -> 100% |
| `concurrency=(3, 3)` (fixed pool) | With an int, the vLLM stage autoscales from 1 replica; v1 stayed at 1 GPU | v2: 3 GPUs used |
| `structured_outputs_config={"backend": "xgrammar", "disable_any_whitespace": True}` in `engine_kwargs`; `max_tokens` 256 -> 384 | v2 at 2,000 rows had 2 bad records: a newline loop (1,400 chars) and one cut at 256 tokens. Compact JSON can't loop on whitespace and uses fewer tokens | v4: 100% on 2,000 |
| Removed the 10-CPU / 1-GPU `resource_limits` cap | It blocked scaling | v2 |
| A product whose image fails to download still gets a record, from its title alone | One record per product; one 404 doesn't kill a 38M-row job | (no failed downloads in the test data) |

Dead ends, kept for the record:
- **v3**: `maxLength` on the strings made the model pad with spaces until `max_tokens` (16 bad of 2,000), and
  `disable_any_whitespace` *per request* was silently ignored: vLLM 0.29 reads it only from the engine config.
- **v4, first try**: `disable_any_whitespace` in the engine config with the default `backend="auto"` stops the
  engine at startup (`ValidationError: only supported for xgrammar and guidance backends`). Setting the
  backend explicitly fixed it.

## Where the bottleneck is now

The GPUs. On every T4, the vLLM KV cache is 97–99% full at ~150 running requests, with requests waiting
(v4 logs). The CPU side is cheap: download + decode + chat template + tokenize + detokenize + write total
~35 CPU-seconds per 2,000 rows (`v2-fixed-3gpu-2000/stats.txt`), about **0.1 CPU per T4** at full speed.
The 8 CPUs on each g4dn.2xlarge cover it, so **the m5.4xlarge CPU group isn't needed**, and adding it wouldn't speed
anything up. Throughput now scales with the number of GPUs.

## Recommended cluster and time for 38M products

Measured: ~4 rows/s per T4 at steady state (lower end of 3.6–5). 38M rows ≈ **2,600 T4-hours**.

| Cluster | Time for 38M |
|---|---|
| Baseline (1 pod, 1 T4, 1.9 rows/s) | ~236 days |
| This pipeline, 3 T4s (what we tested) | ~37 days |
| **Recommended: 40 × g4dn.2xlarge (1 T4 + 8 CPUs each), `concurrency=(40, 40)`** | **~2.8 days** |
| 100 × g4dn.2xlarge | ~1.1 days |

- GPU worker nodes only: each node's own CPUs run the CPU stages. Head node m5.2xlarge, no CPU workers.
- Startup (~2.5 min per replica) is noise at this scale.
- Not measured, worth a test before the full run: a 24 GB GPU (L4, g6.xlarge). The T4 is KV-cache-bound, and
  an L4 adds bf16 and 50% more memory. It probably gives more rows per dollar, but I didn't run it.
- For the 38M run: write to object storage instead of `/mnt/cluster_storage`, run the input as many parquet
  files, and run it as an Anyscale Job with retries. The skill's README covers job-level checkpointing.

## Choices I made where the skill says to ask

| Question | Choice |
|---|---|
| Path | Ray Data LLM (`ray.data.llm`): Qwen3-VL is supported by vLLM 0.29 |
| Model fit (Gate E) | Qwen3-VL-2B in fp16 is ~4.5 GB of weights; fits a 16 GB T4 with room for KV cache. `dtype=half` (T4 has no bf16), `gpu_memory_utilization=0.85` |
| Thinking mode | Not applicable: `-Instruct` is the non-thinking variant |
| Prompt length | `max_model_len=4096`: prompt ~150 tokens + image (median 460×280 px, capped at 512 px) + 384 output. No truncation needed |
| Image size | Kept native size and only shrank outliers above 512 px, so outputs match the baseline's inputs |
| Failure policy | Failed download -> title-only record; engine errors fail the job (strict) |
| Output | Same as before: `product_id`, `title`, `raw_output` (JSON text), parquet, overwrite |
| Priority | Throughput first |
| Environment | Ray 2.60.1, vLLM 0.29.0, image `anyscale/ray-llm:2.60.1-py312-cu130`; ran in this workspace, no jobs |
