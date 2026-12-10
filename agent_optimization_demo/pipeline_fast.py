"""The fixed pipeline: the same output as pipeline.py, built from clear Ray Data stages.

    python pipeline_fast.py --run-name fast --limit 300
    python pipeline_fast.py --run-name fast-3gpu --limit 1000 --gpus 3 --cpu-only-nodes

1. read      the catalog parquet, in small blocks so every GPU gets work
2. download  every image with Ray Data's download(), many in flight (CPU)
3. resize    decode, shrink to at most 448 px, re-encode as JPEG     (CPU)
4. enrich    Qwen3-VL with ray.data.llm: vLLM keeps the GPU full,   (GPU)
             and a JSON schema makes every answer match the schema
5. write     parquet
"""
import argparse
import base64
import io
from typing import Annotated

import ray
from pydantic import BaseModel, Field
from ray.data.expressions import download
from ray.data.llm import build_processor, vLLMEngineProcessorConfig

from measure import measure_run
from pipeline import CATALOG, MODEL, PROMPT

MAX_SIDE = 448


class Record(BaseModel):
    # Length limits make the grammar close every string: a small model can loop inside a string.
    category: Annotated[str, Field(max_length=60)]
    attributes: Annotated[list[Annotated[str, Field(max_length=60)]], Field(min_length=3, max_length=3)]
    search_tags: Annotated[list[Annotated[str, Field(max_length=60)]], Field(min_length=5, max_length=5)]
    description: Annotated[str, Field(max_length=300)]


def resize_images(batch):
    from PIL import Image

    resized = []
    for data in batch["image_bytes"]:
        image = Image.open(io.BytesIO(data)).convert("RGB")
        image.thumbnail((MAX_SIDE, MAX_SIDE))
        buf = io.BytesIO()
        image.save(buf, "JPEG", quality=90)
        resized.append(buf.getvalue())
    batch["image_bytes"] = resized
    return batch


def to_request(row):
    image_url = "data:image/jpeg;base64," + base64.b64encode(row["image_bytes"]).decode()
    return dict(
        messages=[{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": image_url}},
            {"type": "text", "text": PROMPT.format(title=row["title"])},
        ]}],
        sampling_params=dict(temperature=0.0, max_tokens=256,
                             structured_outputs=dict(json=Record.model_json_schema())),
    )


def from_response(row):
    return {"product_id": row["product_id"], "title": row["title"], "raw_output": row["generated_text"]}


def build(limit=None, gpus=1, batch_size=32, cpu_only_nodes=False):
    # CPU stages can run on the CPU-only node group, so the GPU nodes only run the model.
    cpu_nodes = {"label_selector": {"ray.io/node-group": "16cpu-64gb"}} if cpu_only_nodes else {}

    enrich = build_processor(
        vLLMEngineProcessorConfig(
            model_source=MODEL,
            engine_kwargs=dict(dtype="half", max_model_len=4096, limit_mm_per_prompt={"image": 1},
                               # Compact JSON: no free whitespace for the model to loop on.
                               structured_outputs_config={"backend": "xgrammar", "disable_any_whitespace": True}),
            prepare_multimodal_stage=True,
            batch_size=batch_size,
            concurrency=gpus,
        ),
        preprocess=to_request,
        postprocess=from_response,
    )

    ds = ray.data.read_parquet(CATALOG)
    if limit:
        ds = ds.limit(limit)
    # The catalog is one file. Small blocks let every GPU replica take work at the same time.
    ds = ds.repartition(target_num_rows_per_block=batch_size)
    ds = ds.with_column("image_bytes", download("image_url"))
    ds = ds.map_batches(resize_images, batch_size=64, **cpu_nodes)
    return enrich(ds)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--cpu-only-nodes", action="store_true")
    args = p.parse_args()

    ray.init(address="auto", runtime_env={"env_vars": {
        "HF_HOME": "/mnt/user_storage/hf_cache", "HF_HUB_OFFLINE": "1"}})
    measure_run(args.run_name, build(args.limit, args.gpus, args.batch_size, args.cpu_only_nodes))
