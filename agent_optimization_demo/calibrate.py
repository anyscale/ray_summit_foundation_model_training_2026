"""Calibration, used once to size the demo (not part of the demo itself).

Measures, on the cluster's own CPUs and GPU:
  - ms to decode + resize one JPEG, per resolution, at full decode and with JPEG draft mode
  - images/s a T4 embeds for a few candidate models (fp16, batch 64)
"""
import io
import time

import ray

from make_data import make_jpeg


@ray.remote(num_cpus=1)
def decode_ms(width, height, n=8):
    from PIL import Image

    data = [make_jpeg(s, width, height) for s in range(n)]
    out = {"MB": sum(map(len, data)) / n / 1e6}
    for mode in ("full", "draft"):
        t0 = time.perf_counter()
        for d in data:
            img = Image.open(io.BytesIO(d))
            if mode == "draft":
                img.draft("RGB", (448, 448))
            img.convert("RGB").resize((224, 224), Image.BILINEAR)
        out[mode] = (time.perf_counter() - t0) / n * 1000
    return width, height, out


@ray.remote(num_gpus=1)
def gpu_rate(name, batch=64, iters=20):
    import torch
    import torchvision

    model = getattr(torchvision.models, name)(weights=None).eval().cuda().half()
    x = torch.randn(batch, 3, 224, 224, device="cuda", dtype=torch.half)
    with torch.no_grad():
        for _ in range(3):
            model(x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            model(x)
        torch.cuda.synchronize()
    params = sum(p.numel() for p in model.parameters())
    return name, batch * iters / (time.perf_counter() - t0), params * 4 / 1e9


ray.init(address="auto", log_to_driver=False)
for w, h, r in ray.get([decode_ms.remote(w, h) for w, h in [(2000, 2000), (3000, 3000), (4000, 3000), (6000, 4000)]]):
    print(f"decode {w}x{h}: {r['MB']:.2f} MB/img  full {r['full']:.0f} ms  draft {r['draft']:.0f} ms")
for name, rate, gb in ray.get([gpu_rate.remote(m) for m in ["resnet50", "vit_b_16", "vit_l_16"]]):
    print(f"gpu {name}: {rate:.0f} img/s fp16  ({gb:.2f} GB fp32 weights)")
