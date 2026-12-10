# Agent optimization demo

An agent gets a slow image embedding pipeline and one instruction: "this is slow, fix it." It reads Ray
Data's stats, finds the bottleneck, proves each change with a sweep, adds CPU-only nodes to get past a
single-pod ceiling, and writes a report.

```
parquet manifest -> download (S3) -> decode + resize (CPU) -> embed, ViT-B/16 (GPU) -> write parquet
```

The baseline runs the way many pipelines start: on one pod with 1 GPU and 10 CPUs, large JPEGs
(4000x3000), and images that are decoded and normalized on the CPU.

## Cluster

An Anyscale workspace on `anyscale/ray:2.60.1-py313-cu130`:

| Node group | Instance | Min | Max |
|---|---|---|---|
| head | m5.2xlarge | 1 | 1 |
| GPU workers | g4dn.2xlarge (1x T4) | 2 | 3 |
| CPU workers | m5.4xlarge (16 CPUs) | 0 | 4 |

The pipeline uses 1 GPU. The CPU group gives the agent somewhere to scale out to.

## Set up once

```bash
pip install torch==2.9.1 torchvision==0.24.1   # a workspace installs it on every node
python check_env.py                            # versions, APIs, nodes
python make_data.py                            # 256 large JPEGs in S3 + a 20,000-row manifest
python pipeline.py --run-name baseline         # the "before" numbers
```

## Run the agent

Start Claude Code in this folder and paste the prompt from `AGENT_PROMPT.md`. If a router or proxy is set
in the shell, unset it first:

```bash
unset HTTPS_PROXY https_proxy ANTHROPIC_BASE_URL ANTHROPIC_CUSTOM_HEADERS API_TIMEOUT_MS ANTHROPIC_MODEL \
  ANTHROPIC_SMALL_FAST_MODEL CLAUDE_CODE_SUBAGENT_MODEL ANTHROPIC_DEFAULT_{FABLE,HAIKU,OPUS,SONNET}_MODEL
claude
```

Every run writes `metrics.json` (rows/s, GPU busy %) and `stats.txt` (Ray Data per-operator stats) to
`/mnt/cluster_storage/agent_demo/runs/<run-name>/`.

## Files

| File | What it is |
|---|---|
| `pipeline.py` | The slow pipeline the agent gets |
| `AGENT_PROMPT.md` | The prompt for the agent |
| `make_data.py` | Makes the images and the manifest |
| `check_env.py` | Preflight |
| `calibrate.py` | Used once to size the demo: decode ms per image, T4 images/s per model |
