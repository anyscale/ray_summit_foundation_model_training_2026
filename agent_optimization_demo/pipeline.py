"""Product image embeddings: parquet -> download -> decode -> embed -> write.

    python pipeline.py --run-name baseline            # all rows
    python pipeline.py --run-name quick --limit 3000  # a short run

Each run writes to /mnt/cluster_storage/agent_demo/runs/<run-name>/:
  metrics.json  rows/s, wall time, and how busy the GPU stage was
  stats.txt     Ray Data's per-operator stats
"""
import argparse
import io
import json
import os
import time

import numpy as np
import ray
from ray.data.expressions import download

MANIFEST = "/mnt/cluster_storage/agent_demo/manifest_4000x3000"
DEMO_ROOT = "/mnt/cluster_storage/agent_demo"

# Our pod: 1 GPU and 10 CPUs.
NUM_CPUS = 10
NUM_GPUS = 1

IMAGE_SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DECODE_BATCH_SIZE = 16
EMBED_BATCH_SIZE = 32


def decode_and_preprocess(batch):
    from PIL import Image

    pixels = []
    for data in batch["image_bytes"]:
        img = Image.open(io.BytesIO(data)).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
        x = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
        pixels.append(x.transpose(2, 0, 1))  # CHW, ready for the model
    return {"id": batch["id"], "product_id": batch["product_id"], "pixels": np.stack(pixels)}


class Embedder:
    def __init__(self, run_dir):
        import torch
        import torchvision

        os.environ.setdefault("TORCH_HOME", f"{DEMO_ROOT}/torch_home")
        model = torchvision.models.vit_b_16(weights=torchvision.models.ViT_B_16_Weights.IMAGENET1K_V1)
        model.heads = torch.nn.Identity()  # 768-d image embedding
        self.model = model.eval().cuda().half()
        self.telemetry = Telemetry(run_dir)

    def __call__(self, batch):
        import torch

        start = time.time()
        x = torch.from_numpy(batch["pixels"]).cuda().half()
        with torch.no_grad():
            emb = self.model(x).float().cpu().numpy()
        self.telemetry.record(len(emb), start, time.time())
        return {"id": batch["id"], "product_id": batch["product_id"], "embedding": list(emb)}


class Telemetry:
    """Time the GPU stage spends on batches, written to the run folder (one file per GPU actor)."""

    def __init__(self, run_dir):
        self.path = os.path.join(run_dir, f"gpu_stage_{os.getpid()}.json")
        self.rows, self.busy_s, self.first, self.last = 0, 0.0, None, None

    def record(self, rows, start, end):
        self.rows += rows
        self.busy_s += end - start
        self.first = self.first or start
        self.last = end
        with open(self.path, "w") as f:
            json.dump({"rows": self.rows, "busy_s": self.busy_s, "first": self.first, "last": self.last}, f)


def build(run_dir, limit=None):
    ctx = ray.data.DataContext.get_current()
    ctx.execution_options.resource_limits = ray.data.ExecutionResources(cpu=NUM_CPUS, gpu=NUM_GPUS)

    ds = ray.data.read_parquet(MANIFEST)
    if limit:
        ds = ds.limit(limit)
    ds = ds.with_column("image_bytes", download("image_uri"))
    ds = ds.map_batches(decode_and_preprocess, batch_size=DECODE_BATCH_SIZE)
    ds = ds.map_batches(Embedder, fn_constructor_kwargs={"run_dir": run_dir},
                        batch_size=EMBED_BATCH_SIZE, num_gpus=1, concurrency=1)
    return ds


def summarize(run_dir, rows_written, wall_s):
    stages = [json.load(open(os.path.join(run_dir, f))) for f in os.listdir(run_dir) if f.startswith("gpu_stage_")]
    first, last = min(s["first"] for s in stages), max(s["last"] for s in stages)
    steady_s = max(last - first, 1e-9)
    return {
        "rows": rows_written,
        "wall_s": round(wall_s, 1),
        "rows_per_s_wall": round(rows_written / wall_s, 1),
        "rows_per_s_steady": round(sum(s["rows"] for s in stages) / steady_s, 1),
        "gpu_stage_busy_pct": round(100 * sum(s["busy_s"] for s in stages) / (steady_s * len(stages)), 1),
        "gpu_actors": len(stages),
        "cluster_cpus": ray.cluster_resources().get("CPU", 0),
        "cluster_gpus": ray.cluster_resources().get("GPU", 0),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True)
    p.add_argument("--limit", type=int)
    args = p.parse_args()

    run_dir = os.path.join(DEMO_ROOT, "runs", args.run_name)
    out_dir = os.path.join(DEMO_ROOT, "embeddings", args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    for f in os.listdir(run_dir):
        os.remove(os.path.join(run_dir, f))

    ray.init(address="auto")
    ds = build(run_dir, args.limit)
    start = time.time()
    ds.write_parquet(out_dir, mode="overwrite")
    wall_s = time.time() - start

    stats = ds.stats()
    with open(os.path.join(run_dir, "stats.txt"), "w") as f:
        f.write(stats)
    rows = ray.data.read_parquet(out_dir).count()
    metrics = summarize(run_dir, rows, wall_s)
    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(stats)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
