"""Run a pipeline and measure it. Every version of the pipeline uses this, so the numbers compare.

    from measure import measure_run
    measure_run("baseline", ds)

Writes to runs/<run_name>/ in this folder (commit them with the branch):
  metrics.json  job duration, rows written per second, GPU utilization, CPU-only nodes used,
                and match_baseline_pct: % of products whose embeddings match the baseline run's
  stats.txt     Ray Data's per-operator stats (where the time went)
The output rows go to /mnt/cluster_storage/embed_demo/<checkout folder>/output/<run_name>/.
The output must have `product_id`, `image_embedding` and `text_embedding` columns.
"""
import json
import os
import subprocess
import threading
import time

import numpy as np
import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = os.path.join(HERE, "runs")
# One output folder per checkout (one worktree per branch), so runs of different branches do not mix.
OUTPUT_DIR = os.path.join("/mnt/cluster_storage/embed_demo", os.path.basename(os.path.dirname(HERE)), "output")


@ray.remote(num_cpus=0)
class GpuSampler:
    """Reads GPU utilization on its node once a second (the same number nvidia-smi shows)."""

    def __init__(self):
        self.samples = []
        self.done = threading.Event()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while not self.done.is_set():
            out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True).stdout
            self.samples.append([float(x) for x in out.split()])
            time.sleep(1)

    def stop(self):
        self.done.set()
        return self.samples


def _watch_nodes(samplers, cluster, done):
    """Start a GPU sampler on every GPU node, and count CPU-only nodes and CPUs, also for nodes that join."""
    while not done.is_set():
        nodes = [n for n in ray.nodes() if n["Alive"]]
        cpu_only = [n for n in nodes if n["Resources"].get("GPU", 0) == 0 and n["Resources"].get("CPU", 0) > 0]
        cluster["cpu_nodes"] = max(cluster["cpu_nodes"], len(cpu_only))
        cluster["cluster_cpus"] = max(cluster["cluster_cpus"], int(sum(n["Resources"].get("CPU", 0) for n in nodes)))
        for node in nodes:
            if node["Resources"].get("GPU", 0) > 0 and node["NodeID"] not in samplers:
                strategy = NodeAffinitySchedulingStrategy(node["NodeID"], soft=False)
                samplers[node["NodeID"]] = GpuSampler.options(scheduling_strategy=strategy).remote()
        done.wait(5)


def _match_baseline_pct(run_name, out):
    """% of products whose image and text embeddings match the baseline run's (cosine > 0.99)."""
    base_dir = os.path.join(OUTPUT_DIR, "baseline")
    if run_name == "baseline" or not os.path.isdir(base_dir):
        return None
    base = ray.data.read_parquet(base_dir).to_pandas()
    both = out.merge(base, on="product_id", suffixes=("", "_base"))
    if both.empty:
        return 0.0
    ok = np.ones(len(both), dtype=bool)
    for col in ["image_embedding", "text_embedding"]:
        a, b = np.stack(both[col].to_numpy()), np.stack(both[col + "_base"].to_numpy())
        cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        ok &= cos > 0.99
    return round(100 * ok.mean(), 1)


def measure_run(run_name, ds):
    run_dir = os.path.join(RUNS_DIR, run_name)
    out_dir = os.path.join(OUTPUT_DIR, run_name)
    os.makedirs(run_dir, exist_ok=True)

    samplers, cluster, done = {}, {"cpu_nodes": 0, "cluster_cpus": 0}, threading.Event()
    watcher = threading.Thread(target=_watch_nodes, args=(samplers, cluster, done), daemon=True)
    watcher.start()
    start = time.time()
    ds.write_parquet(out_dir, mode="overwrite")
    wall_s = time.time() - start
    done.set()
    watcher.join()

    # Mean utilization per GPU over the run. A GPU that did no work is left out.
    per_gpu = []
    for samples in ray.get([s.stop.remote() for s in samplers.values()]):
        for gpu in zip(*samples):
            per_gpu.append(sum(gpu) / len(gpu))
    used = [u for u in per_gpu if u > 1]

    out = ray.data.read_parquet(out_dir).to_pandas()
    metrics = {
        "run": run_name,
        "rows": len(out),
        "duration_s": round(wall_s, 1),
        "rows_per_s": round(len(out) / wall_s, 1),
        "gpus_used": len(used),
        "gpu_util_pct": round(sum(used) / len(used), 1) if used else 0.0,
        "cpu_nodes": cluster["cpu_nodes"],
        "cluster_cpus": cluster["cluster_cpus"],
        "match_baseline_pct": _match_baseline_pct(run_name, out),
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    stats = ds.stats()
    with open(os.path.join(run_dir, "stats.txt"), "w") as f:
        f.write(stats)
    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(stats)
    print(json.dumps(metrics, indent=2))
    return metrics
