"""S3 · measurements on MY application (parcel classifier), used to size the design.

Run from repo root (needs the GPU env + data/cifar10k.npz + results/s1/ckpt_channels_last_rep.pt):
    python submission/s3/tools/measure_serving.py

1. GPU tier: images/s and per-batch latency of the final lab/s1/pipeline.py at batch 16..256
   (same infer_step the S1 bench measured, sync before every clock read).
2. CPU tier: cost of decoding one camera JPEG crop + resize to 32x32 uint8 on ONE core (PIL),
   i.e. the pure-Python/C preprocessing a station request needs before the GPU.
Writes submission/s3/measure_serving.json.
"""
from __future__ import annotations

import io
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from lab.common import DATA, RESULTS, fingerprint, now  # noqa: E402
import lab.s1.pipeline as p  # noqa: E402


def gpu_sweep(batches=(16, 32, 64, 128, 256), reps=30):
    dev = torch.device("cuda")
    state = torch.load(RESULTS / "s1" / "ckpt_channels_last_rep.pt", map_location="cpu", weights_only=True)
    m = p.build_model(); m.load_state_dict(state); m = p.prepare_for_inference(m, dev)
    x_all = torch.from_numpy(np.load(DATA / "cifar10k.npz")["x_test"]).to(dev)
    out = {}
    for b in batches:
        x = x_all[:b]
        for _ in range(5):
            p.infer_step(m, x)
        torch.cuda.synchronize()
        lat = []
        for _ in range(reps):
            t0 = time.perf_counter(); p.infer_step(m, x); torch.cuda.synchronize()
            lat.append((time.perf_counter() - t0) * 1000)
        p50 = statistics.median(lat)
        q = statistics.quantiles(lat, n=20)
        out[b] = {"p50_ms": round(p50, 3), "p95_ms": round(q[18], 3), "img_s": round(b / (p50 / 1000), 1)}
        print(f"  gpu batch {b:4d}: p50 {p50:7.2f} ms  p95 {q[18]:7.2f} ms  {b / (p50 / 1000):9.0f} img/s")
    return out


def cpu_decode(n=2000, crop=128):
    """Camera crop arrives as a JPEG (assume 128x128, quality 90). Decode + resize to 32x32 on 1 core."""
    x = np.load(DATA / "cifar10k.npz")["x_test"]
    blobs = []
    for i in range(200):
        buf = io.BytesIO()
        Image.fromarray(x[i]).resize((crop, crop), Image.BILINEAR).save(buf, "JPEG", quality=90)
        blobs.append(buf.getvalue())
    t0 = time.perf_counter()
    for i in range(n):
        im = Image.open(io.BytesIO(blobs[i % len(blobs)])).convert("RGB").resize((32, 32), Image.BILINEAR)
        np.asarray(im)
    dt = (time.perf_counter() - t0) / n
    size = statistics.mean(len(b) for b in blobs)
    print(f"  cpu decode+resize {crop}x{crop} JPEG ({size / 1024:.1f} KB): {dt * 1000:.3f} ms/img on 1 core "
          f"= {1 / dt:.0f} img/s/core")
    return {"crop_px": crop, "jpeg_kb": round(size / 1024, 2), "ms_per_img": round(dt * 1000, 4),
            "img_s_per_core": round(1 / dt, 1)}


if __name__ == "__main__" and "--cpu-infer" not in sys.argv:
    res = {"time": now(), "fingerprint": fingerprint(), "gpu_batch_sweep": gpu_sweep(), "cpu_decode": cpu_decode()}
    path = ROOT / "submission" / "s3" / "measure_serving.json"
    path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path}")


def cpu_infer(threads=(1, 4), batch=16, reps=20):
    """Cheaper option: the same ResNet-18 on CPU only (fp32, NCHW). Runs on the CPU of the same machine (model and tensors on CPU):
        python submission/s3/tools/measure_serving.py --cpu-infer
    Appends to measure_serving.json under "cpu_infer"."""
    import torch.nn.functional as F
    state = torch.load(RESULTS / "s1" / "ckpt_channels_last_rep.pt", map_location="cpu", weights_only=True)
    import torchvision
    m = torchvision.models.resnet18(num_classes=10); m.load_state_dict(state); m.eval()
    x = torch.from_numpy(np.load(DATA / "cifar10k.npz")["x_test"][:batch]).permute(0, 3, 1, 2).float() / 255
    x = F.interpolate(x, size=(64, 64), mode="bilinear", align_corners=False)
    out = {}
    for t in threads:
        torch.set_num_threads(t)
        with torch.no_grad():
            for _ in range(3):
                m(x)
            t0 = time.perf_counter()
            for _ in range(reps):
                m(x)
            dt = (time.perf_counter() - t0) / reps
        out[t] = {"batch": batch, "ms_per_batch": round(dt * 1000, 2), "img_s": round(batch / dt, 1)}
        print(f"  cpu infer threads={t}: {dt * 1000:.1f} ms / batch {batch} = {batch / dt:.0f} img/s")
    return out


if __name__ == "__main__" and "--cpu-infer" in sys.argv:
    path = ROOT / "submission" / "s3" / "measure_serving.json"
    res = json.loads(path.read_text(encoding="utf-8"))
    res["cpu_infer"] = {"torch": torch.__version__, "cpu_count": fingerprint()["cpu_count"], "by_threads": cpu_infer()}
    path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"updated {path}")
