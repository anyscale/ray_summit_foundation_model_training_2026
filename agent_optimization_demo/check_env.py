"""Preflight for the agent optimization demo. Run on the workspace head:

    python check_env.py

Prints the library versions, the Ray Data APIs the pipeline uses, where the
images are stored, and the CPUs and GPUs of every node.
"""
import importlib
import os
import subprocess

import ray

for name in ["ray", "vllm", "torch", "torchvision", "transformers", "PIL", "pyarrow"]:
    try:
        print(f"{name:12} {importlib.import_module(name).__version__}")
    except Exception as e:  # noqa: BLE001 - report every missing package
        print(f"{name:12} MISSING ({e!r})")

try:
    from ray.data.expressions import download  # noqa: F401
    print("ray.data.expressions.download: available")
except Exception as e:  # noqa: BLE001
    print(f"ray.data.expressions.download: MISSING ({e!r})")
print("ray.data.ExecutionResources:", hasattr(ray.data, "ExecutionResources"))
print("ANYSCALE_ARTIFACT_STORAGE:", os.environ.get("ANYSCALE_ARTIFACT_STORAGE"))

ray.init(address="auto", log_to_driver=False)
head = ray.get_runtime_context().get_node_id()
for n in ray.nodes():
    if n["Alive"]:
        r = n["Resources"]
        print(f"node {n['NodeManagerAddress']:15} head={n['NodeID'] == head!s:5} "
              f"CPU={r.get('CPU', 0):4.0f} GPU={r.get('GPU', 0):2.0f}")


@ray.remote(num_gpus=1)
def gpu_info():
    return subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                           "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()


print("GPU:", ray.get(gpu_info.remote(), timeout=600))
