"""Make the demo's input once: 2,000 products with LARGE product images.

The public Amazon images in this catalog are at most 500 px (only about 2 in 10,000 are larger).
Real catalog photos are often 3000-4000 px, and decoding them is what makes an embedding job
CPU-bound. So this script saves each product image at 3000 px (long side) on cluster storage,
and writes a catalog that points to the files.

    python prepare_data.py          # about 1-2 minutes on the 16 CPUs of the 2 GPU nodes
"""
import io
import os

import numpy as np
import ray

SRC = "/mnt/user_storage/vlm-demo/catalog_Electronics_10000.parquet"
OUT = "/mnt/cluster_storage/embed_demo"
LONG_SIDE = 3000
ROWS = 2000


def make_large(batch):
    import requests
    from PIL import Image

    paths = []
    for pid, url in zip(batch["product_id"], batch["image_url"]):
        path = f"{OUT}/images/{pid}.jpg"
        try:
            if not os.path.exists(path):
                im = Image.open(io.BytesIO(requests.get(url, timeout=30).content)).convert("RGB")
                s = LONG_SIDE / max(im.size)
                im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS).save(path, quality=90)
        except Exception:  # noqa: BLE001 - a dead link drops the product
            path = ""
        paths.append(path)
    batch["image_path"] = np.array(paths)
    return batch


if __name__ == "__main__":
    ray.init(address="auto")
    os.makedirs(f"{OUT}/images", exist_ok=True)
    ds = ray.data.read_parquet(SRC).limit(ROWS + 20).repartition(64).map_batches(make_large, batch_size=16)
    ds = ds.filter(lambda r: r["image_path"] != "").drop_columns(["image_url", "source"])
    # 100 files of 20 rows: many blocks, so the work can spread over many CPUs.
    ds.limit(ROWS).repartition(100).write_parquet(f"{OUT}/catalog", mode="overwrite")
    print("rows:", ray.data.read_parquet(f"{OUT}/catalog").count())
