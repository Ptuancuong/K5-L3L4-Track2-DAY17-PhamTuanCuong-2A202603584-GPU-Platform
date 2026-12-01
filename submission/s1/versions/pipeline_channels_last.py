"""Section 1 · the pipeline you optimise.

This file trains ResNet-18 for one epoch on 10k parcel-sized images and then
serves batched predictions. It is correct, and it is slow ON PURPOSE in
several places. Do not guess which: profile first (`python run.py s1 profile`),
name the bottleneck, change ONE thing, re-measure (`python run.py s1 bench --tag ...`).

Contract with the frozen benchmark (lab/s1/bench.py) — keep these names:
    build_model() -> nn.Module
    make_optimizer(model) -> torch.optim.Optimizer
    train_loader() / infer_loader() -> iterable of (x, y)   x: uint8 or float, any layout
    train_one_epoch(model, opt, loader, device) -> list[float]  (per-step losses)
    prepare_for_inference(model, device) -> nn.Module
    infer_step(model, x_on_device) -> logits   (x already moved by the bench)

Optimisation log (one change per bench tag, see submission/s1/OPTIMISE.md):
    workers4     NUM_WORKERS 0 -> 4                      (reverted: slower on Windows/spawn)
    gpu_preproc  PIL resize + normalise per image on CPU -> uint8 32x32 batches,
                 resize + normalise on the GPU; data kept resident in VRAM
                 (attempt 1 indexed on the CPU and was slower, see OPTIMISE.md)
    infer_batch256  INFER_BATCH 16 -> 256
    amp          fp16 autocast (+ GradScaler for training) -> tensor cores
    train_batch64  BATCH_SIZE 16 -> 64 (same lr)
    no_item_sync   keep per-step losses on the GPU, one .cpu() at the end
    channels_last  inference model + input in NHWC (fp16 tensor-core layout)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

from lab.common import DATA

IMAGE_SIZE = 64          # the camera crop size used at the sorting station
BATCH_SIZE = 64         # was 16: training is CPU-dispatch-bound, 4x fewer steps = 4x fewer launches
INFER_BATCH = 256        # was 16: 16 x 64x64 images keep a 6 GB GPU <5 % busy per launch
NUM_WORKERS = 0          # no DataLoader workers: batches are slices of an in-memory tensor
MEAN, STD = (0.491, 0.482, 0.447), (0.247, 0.243, 0.262)


class UInt8Batches:
    """Batches of raw uint8 NHWC 32x32 images straight from memory.

    No per-image Python work and no PIL: one tensor slice per batch, 4x fewer bytes over PCIe
    than float32, and the upscale + normalise happens on the GPU (see gpu_preprocess).
    """

    def __init__(self, split: str, batch: int, shuffle: bool):
        d = np.load(DATA / f"cifar10k.npz")
        self.x = torch.from_numpy(d[f"x_{split}"])            # (N, 32, 32, 3) uint8
        self.y = torch.from_numpy(d[f"y_{split}"]).long()
        self.dataset = torch.utils.data.TensorDataset(self.x, self.y)   # bench reads len(loader.dataset)
        self.batch, self.shuffle = batch, shuffle

    def __len__(self):
        return (len(self.y) + self.batch - 1) // self.batch

    def __iter__(self):
        # The whole split is 30 MB of uint8: keep it resident in VRAM after the first pass, so
        # shuffling/indexing happens on the GPU. Indexing on the CPU (attempt 1) woke the
        # OpenMP pool every step and slowed the kernel-launching main thread down.
        if torch.cuda.is_available() and self.x.device.type != "cuda":
            self.x, self.y = self.x.cuda(), self.y.cuda()
        n = len(self.y)
        order = torch.randperm(n, device=self.x.device) if self.shuffle else None
        for i in range(0, n, self.batch):
            if order is None:
                yield self.x[i:i + self.batch], self.y[i:i + self.batch]
            else:
                idx = order[i:i + self.batch]
                yield self.x[idx], self.y[idx]


_NORM_CACHE: dict = {}


def gpu_preprocess(x: torch.Tensor) -> torch.Tensor:
    """uint8 NHWC 32x32 on the device -> normalised float NCHW 64x64 (same maths as
    ToTensor + bilinear resize + Normalize in the reference, done once per batch on the GPU)."""
    key = (x.device, IMAGE_SIZE)
    if key not in _NORM_CACHE:
        mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
        std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
        _NORM_CACHE[key] = (mean, std)
    mean, std = _NORM_CACHE[key]
    x = x.permute(0, 3, 1, 2).contiguous().float().div_(255.0)   # NCHW, like the fp32 reference
    x = F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
    return (x - mean) / std


def build_model() -> torch.nn.Module:
    return torchvision.models.resnet18(num_classes=10)


def make_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)


def train_loader():
    return UInt8Batches("train", BATCH_SIZE, shuffle=True)


def infer_loader():
    return UInt8Batches("test", INFER_BATCH, shuffle=False)


def train_one_epoch(model, opt, loader, device) -> list[float]:
    model.train()
    losses = []
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)   # fp16 grads can underflow without it
    for step, (x, y) in enumerate(loader):
        x, y = x.to(device), y.to(device)
        x = gpu_preprocess(x)
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            loss = F.cross_entropy(model(x), y)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        losses.append(loss.detach())          # stays on the GPU: no CPU<->GPU sync per step
        if step % 100 == 0:
            print(f"  step {step:4d}  loss {torch.stack(losses[-100:]).float().mean().item():.3f}")
    return [float(v) for v in torch.stack(losses).float().cpu()]   # one transfer at the end


def prepare_for_inference(model, device):
    # NHWC weights: fp16 tensor-core convolutions in cuDNN prefer channels_last,
    # so no NCHW<->NHWC transpose kernels around every conv.
    return model.to(device, memory_format=torch.channels_last).eval()


@torch.no_grad()
def infer_step(model, x):
    x = gpu_preprocess(x).contiguous(memory_format=torch.channels_last)
    with torch.autocast(x.device.type, dtype=torch.float16, enabled=x.device.type == "cuda"):
        return model(x)
