This is the prompt for the live demo. Paste it into Claude Code, started in this folder on the workspace.
Start Claude Code WITHOUT `--permission-mode bypassPermissions`, so you approve each command it runs.

---

`pipeline.py` embeds our product catalog: parquet -> fetch image -> decode -> preprocess -> SigLIP 2 image and text embeddings (GPU) -> parquet. This job is slow. Find out why and fix it. Propose changes and wait for my approval before you launch anything.

- First load the `anyscale-workload-batch-embedding` skill (Anyscale's agent skill for batch embedding) and use its optimization checklist. Change `pipeline.py` in place, and run everything from this folder, with no Anyscale jobs or new workspaces.
- Find the bottleneck from measurements, not by guessing. Every run writes `metrics.json` (duration, rows/s, GPU utilization) and `stats.txt` (Ray Data's per-stage stats) to `runs/<run-name>/` in this folder. The baseline run is `runs/baseline/`.
- Quick runs: `python pipeline.py --run-name <name> --limit 2000`. Keep `measure_run` so the numbers compare. Run Python from this folder.
- Keep the output the same: same model, same images, and `product_id`, `image_embedding` and `text_embedding` columns. `match_baseline_pct` in `metrics.json` must stay at 100.
- Today it runs on one pod: 1 GPU and 10 CPUs. Keep the 1 GPU. You may add CPU-only nodes: the `16cpu-64gb` group, m5.4xlarge with 16 CPUs, 0 to 4 nodes.
- Report in two numbers: job duration on the 2,000 products and rows written per second. Write `REPORT.md`: before and after, the per-stage diagnosis, your fixes in three tiers (code, config, infrastructure), a sizing table of CPU-only nodes against throughput and cost per hour (AWS on-demand: m5.4xlarge $0.768/h, g4dn.2xlarge $0.752/h), and the time for 38M products.
