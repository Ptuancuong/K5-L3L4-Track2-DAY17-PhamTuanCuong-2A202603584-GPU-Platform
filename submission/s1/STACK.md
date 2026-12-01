# S1 · Stack phần cứng → framework trên máy của tôi

Nguồn: [`results/env.json`](../../results/env.json) (do `python run.py check env` sinh ra) và `nvidia-smi`.
Môi trường: **GPU local** — laptop Windows 11, 16 luồng CPU (AMD64), không dùng Colab/Kaggle.

```
┌──────────────────────────────────────────────────────────────┐
│ Code của tôi        lab/s1/pipeline.py (ResNet-18, 64×64)      │
├──────────────────────────────────────────────────────────────┤
│ Framework           PyTorch 2.14.1+cu130 · torchvision         │  pip wheel, Python 3.14.3 (venv)
│                     (mang theo CUDA runtime 13.0, cuDNN 9.24,  │  → runtime nằm TRONG wheel,
│                      cuBLAS…)                                  │    không cần cài CUDA Toolkit
├──────────────────────────────────────────────────────────────┤
│ CUDA runtime        13.0  (torch.version.cuda)                 │  user-space, đi cùng wheel
│ cuDNN               92400 = 9.24.0                             │
├──────────────────────────────────────────────────────────────┤
│ Driver (user mode)  NVIDIA 621.40 · hỗ trợ CUDA tối đa 13.5    │  nvidia-smi "CUDA UMD Version"
│ Driver (kernel)     KMD 621.40 · chế độ WDDM (Windows)         │
├──────────────────────────────────────────────────────────────┤
│ Bus                 PCIe Gen4 x16 (tối đa)                     │
├──────────────────────────────────────────────────────────────┤
│ Phần cứng           GeForce RTX 3060 Laptop GPU · 6 GB GDDR6   │
│                     Ampere GA106 · compute capability sm_86   │
│                     tensor core thế hệ 3 (fp16/bf16/tf32)      │
└──────────────────────────────────────────────────────────────┘
```

Quy tắc tương thích đọc từ dưới lên: **driver phải ≥ mức CUDA mà runtime yêu cầu**
(driver 621.40 hỗ trợ CUDA 13.5 ≥ runtime 13.0 → chạy được), và **binary kernel trong wheel
phải có SASS cho sm_86 hoặc PTX đủ cũ để JIT lên sm_86**.

## Câu 1 · Wheel build cho CUDA mới hơn mức driver hỗ trợ báo lỗi gì, ở tầng nào?

Ví dụ: cài wheel `cu130` lên máy có driver chỉ hỗ trợ CUDA 12.4. `import torch` vẫn được, nhưng
`torch.cuda.is_available()` trả `False` kèm cảnh báo kiểu
`CUDA initialization: The NVIDIA driver on your system is too old (found version 12040)`,
hoặc khi gọi kernel: `RuntimeError: CUDA error: CUDA driver version is insufficient for CUDA runtime version`
(`cudaErrorInsufficientDriver`).

Lỗi nằm ở **ranh giới CUDA runtime ↔ driver**: runtime 13.0 đóng gói trong wheel gọi vào driver
API (`libcuda` / `nvcuda.dll`) và driver từ chối vì phiên bản quá cũ. Phần cứng và code đều
không sai; cách sửa là **nâng driver** hoặc **cài wheel build cho CUDA cũ hơn** (ví dụ `cu121`).
Trên máy tôi điều này không xảy ra vì driver hỗ trợ đến 13.5.

## Câu 2 · Image chỉ build cho `sm_90` chạy trên GPU của tôi (sm_86) sẽ ra sao?

`sm_90` là Hopper (H100). Nếu image chỉ chứa SASS cho `sm_90` mà không kèm PTX tương thích:
CUDA không thể chạy binary của kiến trúc **mới hơn** trên GPU **cũ hơn** (SASS chỉ tương thích
xuôi trong cùng major, và PTX chỉ JIT được lên kiến trúc ≥ kiến trúc của nó).
Kết quả: `torch.cuda.is_available()` vẫn có thể là `True`, nhưng PyTorch cảnh báo
`NVIDIA GeForce RTX 3060 Laptop GPU with CUDA capability sm_86 is not compatible with the current
PyTorch installation… supports sm_90`, và kernel đầu tiên chết với
`RuntimeError: CUDA error: no kernel image is available for execution on the device`.

Lỗi ở **tầng binary của framework/thư viện** (fatbin trong wheel/image), không phải driver.
Cách sửa: dùng image build với `TORCH_CUDA_ARCH_LIST` có `8.6` (hoặc có PTX cho 8.0 để JIT).
Wheel chính thức `cu130` tôi đang dùng có sẵn kernel cho sm_86 nên chạy được.

## Ghi chú về máy này

- 6 GB VRAM là giới hạn cứng khi chọn batch lớn (ResNet-18 64×64 vẫn dư nhiều).
- GPU laptop: xung và công suất phụ thuộc chế độ nguồn và nhiệt; số đo có thể dao động vài
  phần trăm giữa các lượt.
- Windows dùng chế độ WDDM, mỗi lần launch kernel tốn hơn TCC/Linux một chút. Với batch nhỏ,
  overhead mỗi kernel đáng kể hơn.
