This is the prompt for the live demo. Paste it into Claude Code, started in this folder on the workspace.

---

`pipeline.py` embeds our product images: parquet -> download -> decode -> embed -> write. It is too slow. We have 38M images, and today it runs on one pod with 1 GPU and 10 CPUs. Fix it.

- Find the bottleneck from Ray Data's stats, not by guessing. Every run writes `stats.txt` and `metrics.json` to `/mnt/cluster_storage/agent_demo/runs/<run-name>/`.
- Quick runs: `python pipeline.py --run-name <name> --limit 3000`.
- Run a sweep that proves each change, and keep the output the same (one 768-d embedding per row).
- You may add CPU-only nodes: the cluster has a `16cpu-64gb` worker group (m5.4xlarge, 0 to 4 nodes). Use 1 GPU.
- Write `REPORT.md`: before and after rows/s, GPU busy %, what you changed and why, the cluster size you recommend, and the time for 38M images.
