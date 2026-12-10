"""Make the demo dataset: large product-style JPEGs in S3, and a Parquet manifest that points at them.

    python make_data.py                      # 256 unique 4000x3000 JPEGs, 20,000 manifest rows

The manifest repeats the unique images, so a run can be as long as needed without making
more images. Every row is still downloaded and decoded, so the cost per row is real.
"""
import argparse
import io
import os

import numpy as np
import pyarrow as pa
import pyarrow.fs as pafs
import pyarrow.parquet as pq
import ray

DEFAULT_ROOT = os.path.join(os.environ.get("ANYSCALE_ARTIFACT_STORAGE", "/mnt/cluster_storage"), "agent_demo")
MANIFEST_ROOT = "/mnt/cluster_storage/agent_demo"


def make_jpeg(seed: int, width: int, height: int) -> bytes:
    """A product-photo-like image: smooth background, solid shapes, sensor noise."""
    from PIL import Image, ImageDraw

    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, size=(height // 400 + 2, width // 400 + 2, 3), dtype=np.uint8)
    img = Image.fromarray(small).resize((width, height), Image.BICUBIC)
    draw = ImageDraw.Draw(img)
    for _ in range(int(rng.integers(6, 16))):
        x0, y0 = int(rng.integers(0, width)), int(rng.integers(0, height))
        x1, y1 = x0 + int(rng.integers(width // 10, width // 2)), y0 + int(rng.integers(height // 10, height // 2))
        color = tuple(int(c) for c in rng.integers(0, 256, 3))
        (draw.ellipse if rng.random() < 0.5 else draw.rectangle)([x0, y0, x1, y1], fill=color)
    arr = np.asarray(img, dtype=np.int16) + rng.normal(0, 6, size=(height, width, 3)).astype(np.int16)
    buf = io.BytesIO()
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(buf, "JPEG", quality=90)
    return buf.getvalue()


@ray.remote(num_cpus=1)
def make_and_upload(seeds, width, height, image_dir):
    fs, path = pafs.FileSystem.from_uri(image_dir)
    sizes = []
    for seed in seeds:
        data = make_jpeg(seed, width, height)
        with fs.open_output_stream(f"{path}/img_{seed:05d}.jpg") as f:
            f.write(data)
        sizes.append(len(data))
    return sizes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num-unique", type=int, default=256)
    p.add_argument("--rows", type=int, default=20_000)
    p.add_argument("--width", type=int, default=4000)
    p.add_argument("--height", type=int, default=3000)
    p.add_argument("--manifest-files", type=int, default=40)
    args = p.parse_args()

    tag = f"{args.width}x{args.height}"
    image_dir = f"{DEFAULT_ROOT}/images_{tag}"
    manifest_dir = f"{MANIFEST_ROOT}/manifest_{tag}"

    ray.init(address="auto", log_to_driver=False)
    seeds = list(range(args.num_unique))
    chunks = [seeds[i::32] for i in range(32)]
    sizes = [s for part in ray.get([make_and_upload.remote(c, args.width, args.height, image_dir) for c in chunks])
             for s in part]
    print(f"{len(sizes)} images in {image_dir}, mean {np.mean(sizes) / 1e6:.2f} MB")

    ids = np.arange(args.rows, dtype=np.int64)
    rng = np.random.default_rng(0)
    table = pa.table({
        "id": ids,
        "product_id": [f"P{i:08d}" for i in rng.integers(0, 10**8, args.rows)],
        "category": rng.choice(["apparel", "grocery", "home", "toys", "electronics"], args.rows),
        "image_uri": [f"{image_dir}/img_{i % args.num_unique:05d}.jpg" for i in ids],
    })
    os.makedirs(manifest_dir, exist_ok=True)
    rows_per_file = -(-args.rows // args.manifest_files)
    for k in range(args.manifest_files):
        pq.write_table(table.slice(k * rows_per_file, rows_per_file), f"{manifest_dir}/part-{k:03d}.parquet")
    print(f"{args.rows} rows in {manifest_dir} ({args.manifest_files} files)")


if __name__ == "__main__":
    main()
