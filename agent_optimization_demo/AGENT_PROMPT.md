This is the prompt for the live demo. Paste it into Claude Code, started in this folder on the workspace.

---

`pipeline.py` enriches our product catalog: parquet -> download -> decode -> Qwen3-VL -> JSON -> write. It is too slow. We have 38M products, and today it runs on one pod with 1 GPU and 10 CPUs. Fix it.

- First load the `anyscale-workload-ray-data` skill (Anyscale's agent skill for Ray Data batch inference), and use its references and templates to find and fix the problems. Apply it to this pipeline: change `pipeline.py` in place, with no separate artifacts folder, and run everything here, with no Anyscale jobs or new workspaces. Where the skill says to ask the user, make the choice yourself and write it in `REPORT.md`.
- Find the bottleneck from measurements, not by guessing. Every run writes `metrics.json` and `stats.txt` to `runs/<run-name>/` in this folder.
- Quick runs: `python pipeline.py --run-name <name> --limit 300`. Keep `measure_run` so the numbers compare. Every run first starts the model, which takes about 3 minutes.
- Run Python from this folder: on this workspace, `ray.init` uploads the current folder as the job's working directory.
- Prove each change with a run. Keep the output the same: one JSON record per product with `category`, `attributes`, `search_tags` and `description`, in a `raw_output` column. Every record must match the schema: `schema_ok_pct` must be 100%.
- Write idiomatic Ray: clear stages, `ray.data.llm` for the model if it fits.
- You may add CPU-only nodes (the `16cpu-64gb` group: m5.4xlarge, 0 to 4 nodes) and use up to 3 T4 GPUs.
- You have about 30 minutes. Write `REPORT.md`: before and after rows/s, GPU utilization and schema_ok %, what you changed and why, the cluster you recommend, and the time for 38M products.
