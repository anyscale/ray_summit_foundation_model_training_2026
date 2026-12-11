"""Product catalog enrichment: parquet -> download -> decode -> Qwen3-VL -> JSON -> write.

For every product, a vision-language model looks at the product image and the title, and writes
a JSON record: category, attributes, search tags, and a one-line description.

    python pipeline.py --run-name baseline --limit 500
"""
import argparse
import io

import ray

from measure import measure_run

CATALOG = "/mnt/user_storage/vlm-demo/catalog_Electronics_10000.parquet"
MODEL = "Qwen/Qwen3-VL-2B-Instruct"

# Our pod: 1 GPU and 10 CPUs.
NUM_CPUS = 10
NUM_GPUS = 1

PROMPT = """You are a product catalog assistant. Look at the product image and the title.
Return a JSON object with these keys:
  category: one short string, for example "Wireless Earbuds"
  attributes: a list of 3 short strings
  search_tags: a list of 5 short search keywords
  description: one sentence of at most 30 words
Title: {title}
Return only the JSON object."""


class Enricher:
    """Downloads each image, decodes it, and asks the model for the JSON record."""

    def __init__(self):
        from vllm import LLM, SamplingParams

        self.llm = LLM(model=MODEL, dtype="half", max_model_len=8192, limit_mm_per_prompt={"image": 1})
        self.params = SamplingParams(temperature=0.0, max_tokens=256)

    def __call__(self, batch):
        import requests
        from PIL import Image

        conversations = []
        for url, title in zip(batch["image_url"], batch["title"]):
            image = Image.open(io.BytesIO(requests.get(url, timeout=30).content)).convert("RGB")
            conversations.append([{"role": "user", "content": [
                {"type": "image_pil", "image_pil": image},
                {"type": "text", "text": PROMPT.format(title=title)},
            ]}])
        outputs = self.llm.chat(conversations, self.params, use_tqdm=False)
        return {
            "product_id": batch["product_id"],
            "title": batch["title"],
            "raw_output": [o.outputs[0].text for o in outputs],
        }


def build(limit=None):
    ctx = ray.data.DataContext.get_current()
    ctx.execution_options.resource_limits = ray.data.ExecutionResources(cpu=NUM_CPUS, gpu=NUM_GPUS)
    # Comparison run only: all rows are in one block, so one task runs ~45 min with no output, past
    # Ray Data's 1800 s no-progress watchdog (baseline-5000 first attempt). Pipeline otherwise unchanged.
    ctx.execution_no_progress_timeout_s = -1

    ds = ray.data.read_parquet(CATALOG)
    if limit:
        ds = ds.limit(limit)
    return ds.map_batches(Enricher, batch_size=8, num_gpus=1, concurrency=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True)
    p.add_argument("--limit", type=int)
    args = p.parse_args()

    ray.init(address="auto", runtime_env={"env_vars": {
        "HF_HOME": "/mnt/user_storage/hf_cache", "HF_HUB_OFFLINE": "1"}})
    measure_run(args.run_name, build(args.limit))
