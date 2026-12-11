"""Product catalog enrichment: parquet -> download -> decode -> Qwen3-VL -> JSON -> write.

For every product, a vision-language model looks at the product image and the title, and writes
a JSON record: category, attributes, search tags, and a one-line description.

    python pipeline.py --run-name optimized --limit 300

Stages (each is its own Ray Data operator, so each scales and shows up in stats.txt on its own):

    read_parquet                      CPU   product_id, title, image_url
    download(image_url)               CPU   threaded HTTP fetch, many tasks in flight (I/O-bound)
    preprocess                        CPU   decode JPEG, cap size, build the chat messages
    ray.data.llm processor:
      PrepareMultimodal/ChatTemplate/Tokenize   CPU
      vLLMEngine (Qwen3-VL-2B)        GPU   one replica per T4, continuous batching,
                                            JSON-schema guided decoding
      Detokenize                      CPU
    postprocess                       CPU   keep product_id, title, raw_output
    write_parquet                     CPU   (done by measure_run)

Based on the anyscale-workload-ray-data skill template llm_batch_inference_vision_pipeline.
"""
import argparse
import io
import json

import ray
from ray.data.expressions import download
from ray.data.llm import build_processor, vLLMEngineProcessorConfig

from measure import measure_run

CATALOG = "/mnt/user_storage/vlm-demo/catalog_Electronics_10000.parquet"
MODEL = "Qwen/Qwen3-VL-2B-Instruct"  # Instruct variant: no thinking mode, so no <think> tokens.

# Scale-out: one vLLM replica per GPU. The cluster has up to 3 T4s (g4dn.2xlarge, 8 CPUs each);
# CPU stages run on any node, including the 16-CPU m5.4xlarge group when it scales up.
NUM_GPU_REPLICAS = 3
ACCELERATOR = "T4"

ROWS_PER_BLOCK = 64     # small blocks so download/decode run on many CPUs in parallel
LLM_BATCH_SIZE = 32     # rows per request batch sent to a vLLM replica
MAX_CONCURRENT_BATCHES = 8  # batches in flight per replica: 32 x 8 = 256 >= max_num_seqs
MAX_IMAGE_SIDE = 512    # catalog images are small (median ~460x280); this only caps outliers

PROMPT = """You are a product catalog assistant. Look at the product image and the title.
Return a JSON object with these keys:
  category: one short string, for example "Wireless Earbuds"
  attributes: a list of 3 short strings
  search_tags: a list of 5 short search keywords
  description: one sentence of at most 30 words
Title: {title}
Return only the JSON object."""

# The schema the prompt asks for. vLLM guided decoding enforces it, so every record parses.
# No maxLength: it made the model pad strings with whitespace until max_tokens (16 bad of 2,000 in
# v3-strict-json-2000).
SCHEMA = json.dumps({
    "type": "object",
    "properties": {
        "category": {"type": "string"},
        "attributes": {"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 3},
        "search_tags": {"type": "array", "items": {"type": "string"}, "minItems": 5, "maxItems": 5},
        "description": {"type": "string"},
    },
    "required": ["category", "attributes", "search_tags", "description"],
    "additionalProperties": False,
})


def preprocess(row):
    """Decode the downloaded image and build the chat request. Runs on CPU, before the GPU stage.
    A product whose image failed to download still gets a record, from its title alone."""
    from PIL import Image

    content = []
    if row["image_bytes"]:
        image = Image.open(io.BytesIO(row["image_bytes"])).convert("RGB")
        image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
        content.append({"type": "image_pil", "image_pil": image})
    content.append({"type": "text", "text": PROMPT.format(title=row["title"])})
    return {
        "product_id": row["product_id"],
        "title": row["title"],
        "messages": [{"role": "user", "content": content}],
        "sampling_params": {
            "temperature": 0.0,
            "max_tokens": 384,
            "structured_outputs": {"json": SCHEMA},
        },
    }


def postprocess(row):
    return {"product_id": row["product_id"], "title": row["title"], "raw_output": row["generated_text"]}


def build_enricher():
    config = vLLMEngineProcessorConfig(
        model_source=MODEL,
        engine_kwargs={
            "dtype": "half",                # T4 has no bf16
            "max_model_len": 4096,          # prompt ~150 + image <=~300 + output <=384 tokens
            "limit_mm_per_prompt": {"image": 1},
            "gpu_memory_utilization": 0.85,  # skill guidance for 16 GB GPUs is 0.8-0.85
            "max_num_seqs": 256,
            # No free whitespace in the JSON grammar: compact JSON, fewer tokens, no whitespace
            # loops (v2-fixed-3gpu-2000 had a record of 1,400 newlines). vLLM reads this flag only
            # from the engine config; per request it is ignored (v3-strict-json-2000). It needs an
            # explicit backend: with "auto", the engine refuses to start.
            "structured_outputs_config": {"backend": "xgrammar", "disable_any_whitespace": True},
        },
        accelerator_type=ACCELERATOR,
        # A tuple pins a fixed pool: an int lets the vLLM stage autoscale from 1 replica, and it
        # stayed at 1 in our measured run (v1), leaving 2 T4s idle.
        concurrency=(NUM_GPU_REPLICAS, NUM_GPU_REPLICAS),
        batch_size=LLM_BATCH_SIZE,
        max_concurrent_batches=MAX_CONCURRENT_BATCHES,
        prepare_multimodal_stage={"enabled": True},
    )
    return build_processor(config, preprocess=preprocess, postprocess=postprocess)


def build(limit=None):
    ds = ray.data.read_parquet(CATALOG, columns=["product_id", "title", "image_url"])
    if limit:
        ds = ds.limit(limit)
    # The catalog can arrive as a few large files: split it so the CPU stages fan out.
    ds = ds.repartition(target_num_rows_per_block=ROWS_PER_BLOCK)
    ds = ds.with_column("image_bytes", download("image_url"))
    return build_enricher()(ds)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True)
    p.add_argument("--limit", type=int)
    args = p.parse_args()

    ray.init(address="auto", runtime_env={"env_vars": {
        "HF_HOME": "/mnt/user_storage/hf_cache", "HF_HUB_OFFLINE": "1"}})
    measure_run(args.run_name, build(args.limit))
