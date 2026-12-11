"""Item embedding: catalog parquet -> fetch image -> decode -> preprocess -> SigLIP 2 (GPU) -> parquet.

For every product, the job writes an image embedding and a text embedding (title + description).

    python pipeline.py --run-name baseline --limit 2000
"""
import argparse
import io

import numpy as np
import ray

from measure import measure_run

CATALOG = "/mnt/cluster_storage/embed_demo/catalog"
MODEL = "google/siglip2-base-patch16-224"

# Our pod: 1 GPU and 10 CPUs.
NUM_CPUS = 10
NUM_GPUS = 1

# Per-stage settings.
FETCH_CONCURRENCY = 3
PROCESS_CONCURRENCY = 5
EMB_BATCH_SIZE = 32
EMB_CONCURRENCY = 1


def fetch_and_decode(batch):
    """Reads each image file, decodes it, and shrinks it to 512 x 512."""
    from PIL import Image

    images = []
    for path in batch["image_path"]:
        with open(path, "rb") as f:
            image = Image.open(io.BytesIO(f.read())).convert("RGB")
        images.append(np.asarray(image.resize((512, 512), Image.BILINEAR)))
    return {
        "product_id": batch["product_id"],
        "text": [f"{t}. {d}" for t, d in zip(batch["title"], batch["description"])],
        "image": np.stack(images),
    }


class Preprocess:
    """SigLIP preprocessing on CPU: pixel values for the image tower, token ids for the text tower."""

    def __init__(self):
        from transformers import AutoProcessor

        self.processor = AutoProcessor.from_pretrained(MODEL)

    def __call__(self, batch):
        out = self.processor(images=list(batch["image"]), text=list(batch["text"]), padding="max_length",
                             max_length=64, truncation=True, return_tensors="np")
        return {
            "product_id": batch["product_id"],
            "pixel_values": out["pixel_values"].astype(np.float32),
            "input_ids": out["input_ids"],
        }


class Embedder:
    """SigLIP 2 on the GPU. The model loads once per actor."""

    def __init__(self):
        import torch
        from transformers import AutoModel

        self.torch = torch
        self.model = AutoModel.from_pretrained(MODEL, dtype=torch.float16).to("cuda").eval()

    def _features(self, out):
        out = out if isinstance(out, self.torch.Tensor) else out.pooler_output
        return self.torch.nn.functional.normalize(out.float(), dim=-1).cpu().numpy()

    def __call__(self, batch):
        torch = self.torch
        with torch.inference_mode():
            pixels = torch.from_numpy(batch["pixel_values"]).to("cuda", dtype=torch.float16)
            ids = torch.from_numpy(batch["input_ids"]).to("cuda")
            image = self._features(self.model.get_image_features(pixel_values=pixels))
            text = self._features(self.model.get_text_features(input_ids=ids))
        return {"product_id": batch["product_id"], "image_embedding": image, "text_embedding": text}


def build(limit=None):
    ctx = ray.data.DataContext.get_current()
    ctx.execution_options.resource_limits = ray.data.ExecutionResources(cpu=NUM_CPUS, gpu=NUM_GPUS)

    ds = ray.data.read_parquet(CATALOG)
    if limit:
        ds = ds.limit(limit)
    ds = ds.repartition(100)
    ds = ds.map_batches(fetch_and_decode, batch_size=16, concurrency=FETCH_CONCURRENCY)
    ds = ds.map_batches(Preprocess, batch_size=16, concurrency=PROCESS_CONCURRENCY)
    return ds.map_batches(Embedder, batch_size=EMB_BATCH_SIZE, num_gpus=1, num_cpus=1,
                          concurrency=EMB_CONCURRENCY)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True)
    p.add_argument("--limit", type=int)
    args = p.parse_args()

    ray.init(address="auto", runtime_env={"env_vars": {
        "HF_HOME": "/mnt/user_storage/hf_cache", "HF_HUB_OFFLINE": "1"}})
    measure_run(args.run_name, build(args.limit))
