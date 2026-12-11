"""Product catalog enrichment: parquet -> download -> decode -> Qwen3-VL -> JSON -> write.

For every product, a vision-language model looks at the product image and the title, and writes
a JSON record: category, attributes, search tags, and a one-line description.

    python pipeline.py --run-name baseline --limit 500

Stages (each one scales on its own):
  1. read      read_parquet                                  (CPU)
  2. download  ray.data.expressions.download(image_url)     (CPU, I/O bound, many concurrent tasks)
  3. decode    PIL decode -> RGB, build the chat request     (CPU)
  4. model     ray.data.llm vLLM processor, one replica/GPU  (GPU, continuous batching,
                                                              JSON-schema-guided decoding)
  5. write     write_parquet (in measure_run)
"""
import argparse
import io

import ray
from ray.data.expressions import download
from ray.data.llm import build_processor, vLLMEngineProcessorConfig

from measure import measure_run

CATALOG = "/mnt/user_storage/vlm-demo/catalog_Electronics_10000.parquet"
MODEL = "Qwen/Qwen3-VL-2B-Instruct"

# Model replicas: one per T4 GPU (the model is 2B, it fits on one GPU).
NUM_GPUS = 3
ROWS_PER_BLOCK = 64

PROMPT = """You are a product catalog assistant. Look at the product image and the title.
Return a JSON object with these keys:
  category: one short string, for example "Wireless Earbuds"
  attributes: a list of 3 short strings
  search_tags: a list of 5 short search keywords
  description: one sentence of at most 30 words
Title: {title}
Return only the JSON object."""

# The same schema the prompt asks for, enforced at decode time, so every record parses.
SCHEMA = {
    "type": "object",
    "properties": {
        "category": {"type": "string"},
        "attributes": {"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 3},
        "search_tags": {"type": "array", "items": {"type": "string"}, "minItems": 5, "maxItems": 5},
        "description": {"type": "string"},
    },
    "required": ["category", "attributes", "search_tags", "description"],
    "additionalProperties": False,
}


def decode(batch):
    """CPU: decode the downloaded bytes into RGB images and build the chat request."""
    from PIL import Image

    batch["messages"] = [
        [{"role": "user", "content": [
            {"type": "image_pil", "image_pil": Image.open(io.BytesIO(data)).convert("RGB")},
            {"type": "text", "text": PROMPT.format(title=title)},
        ]}]
        for data, title in zip(batch["image_bytes"], batch["title"])
    ]
    del batch["image_bytes"]
    return batch


def model_processor():
    config = vLLMEngineProcessorConfig(
        model_source=MODEL,
        engine_kwargs=dict(
            dtype="half",                 # T4 has no bf16
            max_model_len=8192,
            limit_mm_per_prompt={"image": 1},
            max_num_seqs=128,
            gpu_memory_utilization=0.9,
        ),
        concurrency=(NUM_GPUS, NUM_GPUS),  # fixed pool: start every replica up front (an int autoscales from 1)
        batch_size=32,
        max_concurrent_batches=8,
        max_tasks_in_flight_per_actor=4,   # do not pile every block on the first replica that is ready
        prepare_multimodal_stage={"enabled": True, "concurrency": (1, 8)},
        chat_template_stage={"enabled": True, "concurrency": (1, 8)},
        tokenize_stage={"enabled": True, "concurrency": (1, 8)},
        detokenize_stage={"enabled": True, "concurrency": (1, 8)},
    )
    return build_processor(
        config,
        preprocess=lambda row: dict(
            messages=row["messages"],
            sampling_params=dict(temperature=0.0, max_tokens=512,
                                 # 512 so a long record is never cut off mid-JSON
                                 structured_outputs={"json": SCHEMA}),
        ),
        postprocess=lambda row: dict(
            product_id=row["product_id"],
            title=row["title"],
            raw_output=row["generated_text"],
        ),
    )


def build(limit=None):
    ds = ray.data.read_parquet(CATALOG, columns=["product_id", "title", "image_url"])
    if limit:
        ds = ds.limit(limit)
    # Small blocks, so the rows spread over every model replica instead of one or two big blocks.
    ds = ds.repartition(target_num_rows_per_block=ROWS_PER_BLOCK)
    ds = ds.with_column("image_bytes", download("image_url"))
    ds = ds.map_batches(decode, batch_size=32)
    return model_processor()(ds)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True)
    p.add_argument("--limit", type=int)
    args = p.parse_args()

    ray.init(address="auto", runtime_env={"env_vars": {
        "HF_HOME": "/mnt/user_storage/hf_cache", "HF_HUB_OFFLINE": "1"}})
    measure_run(args.run_name, build(args.limit))
