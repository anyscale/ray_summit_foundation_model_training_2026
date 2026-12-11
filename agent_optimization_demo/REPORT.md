# Catalog enrichment: optimization report

All numbers come from `measure_run`, unchanged. Each run's `metrics.json` and `stats.txt` are in
`/mnt/cluster_storage/catalog_demo/runs/<run>/`. Run `python compare.py` to see them side by side.

## Before and after

| Run | Rows | Wall (s) | rows/s | GPUs used | GPU util % | schema_ok % |
|---|---|---|---|---|---|---|
| **baseline** (1 GPU, 10 CPU cap) | 300 | 272.9 | **1.10** | 1 | 68.8 | **65.3** |
| v1 ray.data.llm + guided JSON | 300 | 219.2 | 1.37 | 1 | 47.3 | 100.0 |
| v2 + small blocks | 300 | 168.4 | 1.78 | 1 | 60.7 | 100.0 |
| v3 same code, 1500 rows | 1500 | 466.3 | 3.22 | 1 | 73.5 | 99.9 |
| v4 fixed 3-replica pool + compact JSON | 1500 | 256.1 | 5.86 | 3 | 58.8 | 99.3 ✗ |
| **v5 final** (fixed 3-replica pool) | 1500 | 215.0 | **6.98** | 3 | 66.2 | **100.0** |

Wall time includes about 2–3 minutes of model start-up, so short runs understate the steady rate.
GPU util % is averaged over the whole run, start-up included. During start-up the GPU does no work.

**Steady-state rate.** This rate excludes start-up and is the number that matters for 38M rows.
- Baseline: the model actor spent 152.9 s on 300 rows, so **1.96 rows/s on 1 GPU** (`stats.txt`, `MapBatches(Enricher)`).
- After: one vLLM replica did 1500 rows at about **4.7 rows/s per T4** (v3, `vLLMEngineStageUDF` 4.69 rows/s). With 3 replicas in a fixed pool (v5), the cluster runs at about **14 rows/s**. v5 measured 6.98 rows/s end to end, start-up included.
- So the fix is about **2.4× per GPU** and about **7× on 3 GPUs** in steady state, and about **6.3× end to end** on the measured runs (1.10 → 6.98 rows/s).

## What the measurements showed, and what I changed

1. **Schema failures (65.3%) came from the model, not the code.** The bad records were valid JSON
   with the wrong number of `search_tags` (3 instead of 5).
   **Fix:** guided decoding with a JSON schema (`structured_outputs={"json": SCHEMA}`): 3 attributes
   and 5 search tags, enforced at decode time. The prompt and the output column (`raw_output`) are
   unchanged. Result: 100%.
2. **The baseline actor did everything serially on the GPU worker.** It downloaded each image with
   `requests`, decoded it with PIL, then called `llm.chat` on batches of 8. The GPU sat idle during
   downloads, and batches of 8 starve vLLM's continuous batching.
   **Fix:** split the work into stages:
   `read_parquet → repartition → download() expression (CPU, I/O) → decode map_batches (CPU) → ray.data.llm vLLM processor (GPU) → write`.
   In v5, downloads ran at about 75 rows/s per task and decode at about 180 rows/s per task, far
   faster than the GPU. The model gets up to 8 × 32 rows in flight per replica (`max_num_seqs=128`).
3. **Only 1 of 3 GPUs did any work (v1–v3).** `stats.txt` showed "1 nodes used" for the vLLM
   operator. There were two causes:
   - `limit(300)` produced only 1–2 blocks. **Fix:** `repartition(target_num_rows_per_block=64)`.
   - `concurrency=3` gave an *autoscaling* pool that started with 1 replica. The Ray Data log
     showed `running=1, pending=2` for almost the whole run. **Fix:**
     `concurrency=(3, 3)`, a fixed pool, plus `max_tasks_in_flight_per_actor=4` so the first
     replica that is ready does not take every block. After the fix (v4/v5), all 3 GPUs are used.
4. **A long record was cut off at `max_tokens=256`** (v3: 99.9%). **Fix:** `max_tokens=512`.
   - I also tried compact JSON (`disable_any_whitespace`) with `maxLength` caps (v4). schema_ok
     **fell to 99.3%**: 11 records ran away emitting spaces until `max_tokens`. My best guess is that
     the `maxLength` constraints moved vLLM to a different guided-decoding backend, but I did not
     confirm this. I reverted it. v5, with the plain schema and 512 tokens, reaches 100%.
5. I removed the 10-CPU / 1-GPU `resource_limits` cap, which simulated the single pod, and kept the
   model and the images exactly as before. The images are already ≤500 px, so resizing them was not
   worth the risk of changing the output.

**The bottleneck now is GPU decode on the T4** (vLLM engine stage). Every CPU stage is more than
10× faster per task. Adding CPU nodes would not raise throughput. Adding GPUs would.

## Recommended cluster

- **GPU workers: as many as the budget allows.** Throughput scales linearly with replicas because
  each replica is an independent data-parallel copy of the 2B model. Use `concurrency=(N, N)` with
  N = the number of GPUs.
- **CPU workers (`16cpu-64gb`): 0–1.** The 8 CPUs on each g4dn.2xlarge already cover download,
  decode and tokenize for their GPU. Add 1 m5.4xlarge for every ~20 GPUs if downloads start to lag
  (watch `DownloadURIBytes` in `stats.txt`).
- Within this task's limit (3 × T4, 0–4 CPU nodes): **3 × g4dn.2xlarge + 0 CPU nodes**.

## Time for 38M products (estimates from the steady rates above)

| Setup | rows/s | Time for 38M |
|---|---|---|
| Baseline, 1 T4 | 1.96 | ~224 days |
| New pipeline, 1 T4 | ~4.7 | ~94 days |
| New pipeline, 3 T4 (allowed limit) | ~14 | **~31 days** |
| New pipeline, ~95 T4 replicas | ~440 | ~1 day |

Finishing in days, not weeks, needs more GPUs or faster ones. An L4 or A10G should be roughly
2–3× a T4 per GPU, but I did not measure that here. The pipeline code does not change: set
`NUM_GPUS`.

## Next steps (not done, given the 30-minute budget)

- Pass the image bytes, not decoded PIL images, between stages. The decoded pixels are about
  500 KB/row in the object store (738 MiB queued for 1500 rows in v3). Let
  `PrepareMultimodalStage` decode them. This matters at 38M rows.
- Tune `max_num_seqs` and `batch_size` on the T4 and profile the vision-encoder prefill against
  decode, to get per-GPU util higher than about 66%.
- Run the full catalog as an Anyscale job with the fixed GPU pool sized to the deadline.
