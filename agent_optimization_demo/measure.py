"""Run a pipeline and measure it. Every version of the pipeline uses this, so the numbers compare.

    from measure import measure_run
    measure_run("baseline", ds)

Writes to runs/<run_name>/ in this folder (commit them with the branch):
  metrics.json  rows/s, GPU utilization, schema_ok % (records that match the schema)
  stats.txt     Ray Data's per-operator stats (where the time went)
The output rows go to /mnt/cluster_storage/catalog_demo/<checkout folder>/output/<run_name>/.
The output must have a `raw_output` column: the model's JSON text.
"""
import json
import os
import subprocess
import threading
import time

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = os.path.join(HERE, "runs")
# One output folder per checkout (one worktree per branch), so runs of different branches do not mix.
OUTPUT_DIR = os.path.join("/mnt/cluster_storage/catalog_demo", os.path.basename(os.path.dirname(HERE)), "output")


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


def _watch_gpu_nodes(samplers, done):
    """Start a sampler on every GPU node, also on nodes that join during the run."""
    while not done.is_set():
        for node in ray.nodes():
            if node["Alive"] and node["Resources"].get("GPU", 0) > 0 and node["NodeID"] not in samplers:
                strategy = NodeAffinitySchedulingStrategy(node["NodeID"], soft=False)
                samplers[node["NodeID"]] = GpuSampler.options(scheduling_strategy=strategy).remote()
        done.wait(5)


def _strings(value, n):
    return isinstance(value, list) and len(value) == n and all(isinstance(v, str) for v in value)


def schema_ok(text):
    """True when the text is one JSON record that matches the schema in the prompt:
    category and description are strings, 3 attributes, 5 search tags. A ```json fence is allowed."""
    text = (text or "").strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        obj = json.loads(text)
    except ValueError:
        return False
    return (isinstance(obj, dict) and isinstance(obj.get("category"), str)
            and isinstance(obj.get("description"), str)
            and _strings(obj.get("attributes"), 3) and _strings(obj.get("search_tags"), 5))


def measure_run(run_name, ds):
    run_dir = os.path.join(RUNS_DIR, run_name)
    out_dir = os.path.join(OUTPUT_DIR, run_name)
    os.makedirs(run_dir, exist_ok=True)

    samplers, done = {}, threading.Event()
    watcher = threading.Thread(target=_watch_gpu_nodes, args=(samplers, done), daemon=True)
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

    out = ray.data.read_parquet(out_dir, columns=["raw_output"]).to_pandas()
    metrics = {
        "run": run_name,
        "rows": len(out),
        "wall_s": round(wall_s, 1),
        "rows_per_s": round(len(out) / wall_s, 2),
        "gpus_used": len(used),
        "gpu_util_pct": round(sum(used) / len(used), 1) if used else 0.0,
        "schema_ok_pct": round(100 * out["raw_output"].map(schema_ok).mean(), 1),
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
