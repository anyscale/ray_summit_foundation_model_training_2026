# Agent optimization demo: item embedding, scaled out with CPU-only nodes

An agent gets a slow embedding job and one instruction: "this job is slow, fix it". It finds the
bottleneck from the job's metrics, proposes fixes for approval, applies them, and scales out with
CPU-only nodes. This is the embedding version of `../agent_optimization_demo/` (a VLM job, where
the GPU is the limit after the fix). Here the CPU stages are the limit, so CPU-only nodes are the fix.

```
catalog parquet -> fetch image -> decode (CPU) -> SigLIP preprocess (CPU) -> SigLIP 2 image + text embedding (GPU) -> parquet
```

The data: 2,000 Amazon Electronics products (Amazon-Reviews-2023). The public images are at most
500 px, so `prepare_data.py` saves each one at 3000 px on cluster storage, to stand in for large
catalog photos. Decoding a 3000 px JPEG takes about 40x the CPU of a 500 px one.

## What is seeded in `pipeline.py`

| Issue | How you see it | Tier of the fix |
|---|---|---|
| Decode and preprocess cannot feed the GPU on 10 CPUs | Fetch/decode stage busy all run, GPU mostly idle | Infrastructure: add CPU-only nodes |
| CPUs split badly between fetch/decode (3) and preprocess (5) | Preprocess waits on fetch/decode in `stats.txt` | Config: retune per stage |
| float32 pixel values shipped from CPU to GPU | 4x the bytes of uint8 per image | Code: send uint8, normalize on the GPU |
| Small GPU batch (32) | GPU batches are tiny | Config |

## Steps

The workspace is the same as for `../agent_optimization_demo/` (2 T4 nodes, CPU group `16cpu-64gb`, 0 to 4 m5.4xlarge).

```bash
python prepare_data.py                                   # once: 2,000 large images, about 1-2 min
python pipeline.py --run-name baseline --limit 2000      # the slow job, about 1-2 min
python compare.py
```

Then give it to the agent, in its own branch and worktree:

```bash
git worktree add -b embed-live ../embed-live agent-optimization-demo
cd ../embed-live/embedding_optimization_demo
python pipeline.py --run-name baseline --limit 2000      # each worktree keeps its own runs and outputs
unset HTTPS_PROXY https_proxy ANTHROPIC_BASE_URL ANTHROPIC_CUSTOM_HEADERS API_TIMEOUT_MS ANTHROPIC_MODEL \
  ANTHROPIC_SMALL_FAST_MODEL CLAUDE_CODE_SUBAGENT_MODEL ANTHROPIC_DEFAULT_{FABLE,HAIKU,OPUS,SONNET}_MODEL
claude          # default permission mode: you approve each command
```

Paste the prompt from `AGENT_PROMPT.md`. `bash run_agent.sh` runs the same prompt unattended.

## Files

| File | What it is |
|---|---|
| `prepare_data.py` | Makes the 2,000-product catalog with 3000 px images (run once) |
| `pipeline.py` | The slow job the agent gets |
| `measure.py` | Runs a pipeline and writes its metrics and stats (every version uses it) |
| `compare.py` | Prints every run's metrics side by side |
| `AGENT_PROMPT.md` | The prompt for the agent |
| `run_agent.sh` | The same prompt, unattended |
