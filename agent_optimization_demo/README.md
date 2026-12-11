# Agent optimization demo: catalog enrichment with a VLM

An agent gets a slow pipeline and one instruction: "this is slow, fix it." It measures the
pipeline, finds the bottleneck, proves each change with a run, scales out past a one-pod limit,
and writes a report.

The pipeline enriches a product catalog. For every product, Qwen3-VL-2B looks at the product
image and the title, and writes one JSON record:

```
parquet catalog -> download image -> decode -> Qwen3-VL (GPU) -> {category, attributes, search_tags, description} -> parquet
```

The data is 10,000 Amazon Electronics products (Amazon-Reviews-2023), with image URLs.

## Step 0: the workspace

| Setting | Value |
|---|---|
| Image | `anyscale/ray-llm:2.60.1-py312-cu130` (vLLM, torch and transformers are in the image) |
| Head | m5.2xlarge |
| GPU workers | g4dn.2xlarge (1x T4), min 2, max 3 |
| CPU workers | m5.4xlarge (16 CPUs), min 0, max 4 |

The baseline uses 1 GPU and 10 CPUs, like one pod. The CPU group and the extra GPUs give the
agent room to scale out.

## Step 1: check the cluster

```bash
python check_env.py
```

## Step 2: run the slow pipeline

```bash
python pipeline.py --run-name baseline --limit 300
```

Every run writes two files to `runs/<run-name>/` in this folder, so you can commit them with the branch:

- `metrics.json`: rows/s, GPU utilization (from nvidia-smi), and `schema_ok_pct`: the % of records that
  parse as JSON and match the schema (4 keys, 3 attributes, 5 search tags)
- `stats.txt`: Ray Data's stats for every operator: where the time went

## Step 3: give it to the agent

Give each agent run its own branch and worktree, so its code changes and its `runs/` stay together:

```bash
git worktree add -b my-agent-run ../my-agent-run agent-optimization-demo
cd ../my-agent-run/agent_optimization_demo
```

Start Claude Code in this folder and paste the prompt from `AGENT_PROMPT.md`. If a router or
proxy is set in the shell, unset it first:

```bash
unset HTTPS_PROXY https_proxy ANTHROPIC_BASE_URL ANTHROPIC_CUSTOM_HEADERS API_TIMEOUT_MS ANTHROPIC_MODEL \
  ANTHROPIC_SMALL_FAST_MODEL CLAUDE_CODE_SUBAGENT_MODEL ANTHROPIC_DEFAULT_{FABLE,HAIKU,OPUS,SONNET}_MODEL
claude
```

## Step 4: compare the runs

```bash
python compare.py
```

## Files

| File | What it is |
|---|---|
| `pipeline.py` | The slow pipeline the agent gets |
| `measure.py` | Runs a pipeline and writes its metrics and stats (every version uses it) |
| `compare.py` | Prints every run's metrics side by side |
| `AGENT_PROMPT.md` | The prompt for the agent |
| `check_env.py` | Preflight: versions, nodes, GPUs |
