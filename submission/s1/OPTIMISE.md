# S1 · Tối ưu pipeline trên một GPU

GPU: **NVIDIA GeForce RTX 3060 Laptop GPU** (6 GB, sm_86), driver 621.40, torch 2.14.1+cu130,
Windows 11, 16 luồng CPU. Stack chi tiết: [STACK.md](STACK.md).
Raw benchmark: `results/s1/bench_<tag>.json`. Code của từng tag lưu ở [`versions/`](versions/).
SHA-256 (16 ký tự đầu) của mỗi file `versions/pipeline_<tag>.py` khớp với `config.pipeline_sha`
trong file bench tương ứng.

## Bảng tổng hợp (`python run.py s1 report`)

| #   | tag                 | thay đổi                                    | train img/s | loss tail | infer img/s | p50 / p95 ms (mỗi batch) |    cold s | agreement |
| --- | ------------------- | ------------------------------------------- | ----------: | --------: | ----------: | -----------------------: | --------: | --------: |
| 0   | `baseline`          | —                                           |       1 153 |     1.886 |       2 735 |       2.42 / 5.10 (b=16) |      0.12 |     1.000 |
| 1   | `workers4`          | `NUM_WORKERS` 0 → 4                         |     **422** |     1.893 |     **112** |             4.49 / 21.57 | **14.93** |     1.000 |
| 2a  | _gpu_preproc lần 1_ | tiền xử lý trên GPU, index trên CPU         |         697 |     1.924 |       2 541 |              5.14 / 9.44 |      0.30 |     0.996 |
| 2   | `gpu_preproc`       | tiền xử lý trên GPU, dữ liệu nằm trong VRAM |       1 301 |     1.845 |       5 610 |              2.48 / 4.18 |      0.11 |     0.996 |
| 3   | `infer_batch256`    | `INFER_BATCH` 16 → 256                      |       1 176 |     1.962 |      10 129 |    24.30 / 24.40 (b=256) |      0.12 |     0.998 |
| 4   | `amp`               | fp16 autocast + GradScaler                  |       1 180 |     1.825 |      14 052 |            17.06 / 17.20 |      0.17 |     0.997 |
| 5   | `train_batch64`     | `BATCH_SIZE` 16 → 64                        |       3 117 |     1.708 |      19 941 |            11.59 / 12.40 |      0.10 |     0.998 |
| 6   | `no_item_sync`      | bỏ `.item()` mỗi step                       |       3 530 |     1.633 |      14 104 |            16.09 / 17.27 |      0.10 |     0.998 |
| 7   | `channels_last`     | inference NHWC                              |       3 767 |     1.648 |      23 811 |             9.43 / 10.07 |      0.16 |     0.999 |
| 7r  | `channels_last_rep` | **chạy lại #7, cùng code**                  |       3 281 |     1.659 |  **19 260** |            12.20 / 12.31 |      0.15 |     0.996 |

Lượt 2a được giữ nguyên ở [`results/s1/attempts/`](../../results/s1/attempts/bench_gpu_preproc_attempt1_cpu_index.json),
code ở [`versions/attempts/`](versions/attempts/pipeline_gpu_preproc_attempt1.py). Lượt này đặt ngoài
`results/s1/bench_*.json` vì tag `gpu_preproc` được đo lại sau khi sửa.

**Lượt được export:** `channels_last_rep`, cho X = 19 260 img/s và T_cold = 0.154 s. So với baseline,
inference **7.0×** và train **2.85×**, loss tail 1.659 < 1.886. Tôi chọn lượt chạy lại (số thấp hơn) thay
vì #7 (23 811 img/s). Cùng một code mà hai lượt lệch nhau khoảng 20 %, và ③ cần một con số không
lạc quan.

### Lưu ý về độ nhiễu của số đo

GPU laptop này bị giới hạn công suất **25 W** (`nvidia-smi`: 17 W / 25 W, xung 1425/2100 MHz khi đo).
Xung GPU thay đổi theo nhiệt và chế độ nguồn. Ví dụ rõ nhất: các tag 4, 5, 6 dùng **cùng một code
inference**, nhưng đo được 14 052, 19 941 rồi 14 104 img/s. Vì vậy tôi chỉ coi thay đổi > ~25 % là có
thật, và đã chạy lại tag cuối (7r) để biết biên độ dao động.

---

## Chẩn đoán trước khi sửa: profile baseline

`python run.py s1 profile --tag baseline` cho kết quả
([`profile_baseline_summary.json`](../../results/s1/profile_baseline_summary.json)):

```
per step (median):  waiting for data   4.3 ms
                    move+compute      16.6 ms
Self CPU time total: 987 ms   ·   Self CUDA time total: 282 ms   (35 step)
```

Đọc số này:

- Mỗi step ~21 ms, trong đó **20 % là chờ dữ liệu** (PIL resize 16 ảnh trên CPU, `num_workers=0`).
- Trong 16.6 ms "move+compute", GPU chỉ bận **282/35 ≈ 8 ms**. CPU mất ~28 ms/step để dispatch các op
  (987 ms / 35). Với batch 16 ảnh 64×64, mỗi kernel quá nhỏ, nên **GPU ngồi chờ CPU phát lệnh**.
- Kernel `nchwToNhwcKernel` chiếm 12 % thời gian GPU: cuDNN phải chuyển layout trước mỗi conv.

Kết luận: nút thắt là **CPU**, gồm tiền xử lý từng ảnh và overhead dispatch theo step. GPU tính chưa phải
nút thắt. Thứ tự sửa: dữ liệu → kích thước batch → mới đến tốc độ tính (AMP, layout).

---

## Từng lượt: nút thắt → đổi gì → trước/sau → vì sao

### 1 · `workers4`: **không giúp gì, chậm đi rất nhiều** (đã hoàn tác)

- **Nút thắt thấy:** 4.3 ms/step chờ dữ liệu, `num_workers=0` nên PIL chạy trên main thread.
- **Đổi:** `NUM_WORKERS = 4`.
- **Trước/sau:** train 1 153 → **422** img/s (0.37×), infer 2 735 → **112** img/s (0.04×), cold 0.12 → **14.9 s**.
- **Vì sao:** Windows chỉ có start method `spawn`, đúng bài học ở ②. Mỗi lần `iter(DataLoader)` lại
  khởi động 4 process Python mới, mỗi process **import lại torch + torchvision** (vài giây), rồi
  pickle dataset 30 MB sang. Bench lặp train loader 1 lần và infer loader 2 lần, mỗi lần đều trả lại
  chi phí khởi động này. Phần việc được song song hóa (resize 16 ảnh, ~4 ms) nhỏ hơn rất nhiều so với
  chi phí spawn. Lời giải đúng là **bỏ hẳn việc tiền xử lý từng ảnh trên CPU** (lượt 2), không phải
  thêm người làm. Nếu dùng `persistent_workers=True` thì chỉ trả chi phí spawn một lần cho mỗi loader,
  nhưng vẫn là 3 lần trong bench, và cold start của inference vẫn chịu chi phí này.

### 2 · `gpu_preproc`: tiền xử lý trên GPU

- **Nút thắt thấy:** cùng nút thắt dữ liệu. Ngoài ra, ảnh 32×32 được phóng lên 64×64 **trên CPU bằng
  PIL**, rồi gửi float32 64×64 qua PCIe. Số byte gấp 4 lần do phóng to, lại gấp 4 lần do float32.
- **Đổi:** giữ cả split dưới dạng tensor uint8 NHWC 32×32. Mỗi batch là một lát cắt tensor (không có
  `Dataset.__getitem__` cho từng ảnh). Trên GPU làm `permute → float/255 → F.interpolate(bilinear) →
normalize`, cùng phép toán với tham chiếu (agreement 0.996).
- **Lần 1 (2a) chậm hơn:** train 1 153 → 697 img/s. Profile lượt này (script nháp) cho thấy GPU vẫn chỉ
  bận ~8 ms/step, nhưng CPU tăng lên ~33 ms/step, và mỗi lần gọi `convolution_backward` tốn 387 µs CPU
  so với 156 µs ở baseline. Nguyên nhân: `x[idx]` (shuffle bằng index_select) chạy trên CPU với pool
  OpenMP 16 luồng. Các luồng này spin chờ việc sau mỗi lần dùng và tranh CPU (cùng ngân sách turbo của
  laptop) với main thread đang phát kernel. Thử A/B: giới hạn `torch.set_num_threads(1)` hoặc đưa dữ liệu
  vào VRAM đều đưa train lên ~1 300–1 400 img/s.
- **Lần 2 (tag `gpu_preproc`):** dữ liệu (30 MB) nằm luôn trong VRAM, shuffle bằng `randperm` trên GPU.
  Train 1 153 → **1 301** img/s (1.13×), infer 2 735 → **5 610** img/s (**2.05×**), p95 5.10 → 4.18 ms.
- **Vì sao train chỉ +13 %:** đã hết 4.3 ms chờ dữ liệu, nhưng nút thắt chính (dispatch ~28 ms/step
  cho batch 16) vẫn còn. Inference tăng gấp đôi vì trước đó một nửa thời gian là PIL.

### 3 · `infer_batch256`

- **Nút thắt thấy:** sau lượt 2, inference là 2.48 ms cho mỗi batch 16 ảnh, tức ~0.15 ms/ảnh mà gần như
  toàn bộ là overhead launch. 16 ảnh 64×64 chỉ dùng một phần rất nhỏ của 6 GB và 30 SM.
- **Đổi:** `INFER_BATCH = 256`.
- **Trước/sau:** infer 5 610 → **10 129** img/s (1.8×). p50 mỗi batch 2.48 → 24.3 ms.
- **Vì sao:** chi phí launch cố định được chia cho 256 ảnh thay vì 16. **Đánh đổi:** throughput tăng
  1.8× nhưng latency mỗi batch tăng 10×. Với SLO 200 ms ở ③ thì batch 256 (~12–24 ms) vẫn thoải mái.
  Còn nếu SLO là 5 ms thì phải quay về batch nhỏ.
- (Train 1 301 → 1 176 ở lượt này là nhiễu, vì code train không đổi.)

### 4 · `amp`: **giúp inference, không giúp gì cho train**

- **Nút thắt thấy:** với batch 256, inference giờ đã bị chặn bởi tính toán fp32 (GPU bận cả 24 ms).
- **Đổi:** `torch.autocast(fp16)` cho cả train (kèm `GradScaler` chống underflow gradient) và inference.
- **Trước/sau:** infer 10 129 → **14 052** img/s (1.39×), p95 24.4 → 17.2 ms, agreement 0.997.
  Train 1 176 → **1 180** img/s (**không đổi**).
- **Vì sao train không nhanh hơn:** RTX 3060 có tensor core fp16, nên AMP làm phần _GPU_ nhanh hơn. Nhưng
  train với batch 16 bị chặn ở _CPU dispatch_ (~28 ms/step), còn GPU vốn chỉ bận ~8 ms. Rút ngắn 8 ms đó
  không đổi được tổng thời gian, vì GPU vẫn phải chờ CPU. AMP còn **thêm** vài kernel mỗi step (cast,
  unscale, kiểm tra inf của GradScaler). Phải sửa đúng nút thắt (lượt 5) thì AMP mới có tác dụng cho train.

### 5 · `train_batch64`

- **Nút thắt thấy:** train vẫn là 625 step × ~13 ms overhead dispatch. Số kernel launch tỉ lệ với
  số step, không tỉ lệ với số ảnh.
- **Đổi:** `BATCH_SIZE = 64`, giữ nguyên lr = 0.05.
- **Trước/sau:** train 1 180 → **3 117** img/s (**2.64×**), epoch 8.5 → 3.2 s. Loss tail 1.825 → **1.708**
  (tốt hơn, dưới ngưỡng 1.15 × 1.886 = 2.17).
- **Vì sao:** số step giảm từ 625 xuống 157, nên số lần dispatch giảm 4 lần mà mỗi kernel vẫn còn nhỏ.
  Loss không tệ đi vì batch 64 cho gradient ít nhiễu hơn với cùng lr. Inference đo được 19 941 nhưng code
  inference không đổi so với #4, đây là xung GPU cao hơn (xem phần nhiễu).

### 6 · `no_item_sync`: **gần như không giúp gì**

- **Nút thắt thấy:** `losses.append(loss.item())` buộc CPU chờ GPU xong ở mỗi step, nên CPU không thể
  phát lệnh trước cho step sau.
- **Đổi:** giữ loss trên GPU (`loss.detach()`), `torch.stack(...).cpu()` một lần ở cuối epoch.
- **Trước/sau:** train 3 117 → 3 530 img/s (+13 %, nằm trong biên độ nhiễu ~20 %). Infer 14 104 (code
  không đổi).
- **Vì sao gần như không giúp:** `GradScaler.step()` **tự gọi `.item()`** trên cờ `found_inf` ở mỗi step
  để quyết định có bỏ qua optimizer step hay không. Vậy dù bỏ `.item()` của mình, vẫn còn một lần đồng
  bộ CPU–GPU mỗi step. Ngoài ra CPU (dispatch) vẫn chậm hơn GPU, nên lần đồng bộ này ít khi bắt CPU chờ
  lâu. Thay đổi này đúng về nguyên tắc, nhưng không phải nút thắt ở máy này.

### 7 · `channels_last` (inference)

- **Nút thắt thấy:** profile baseline có `nchwToNhwcKernel` chiếm 12 % thời gian GPU. Tensor core fp16 của
  cuDNN làm việc trên NHWC, nên với NCHW nó phải chuyển layout quanh mỗi conv.
- **Đổi:** `model.to(memory_format=channels_last)` và input `.contiguous(channels_last)` trong inference.
- **Trước/sau:** infer 14 104 → **23 811** img/s (lượt #7), lặp lại được **19 260** (#7r). p95 17.3 → 10–12 ms.
- **Vì sao:** bỏ được các kernel chuyển layout, và conv fp16 dùng thẳng kernel tensor core NHWC. Gợi ý
  "channels_last chỉ có lợi khi đã dùng fp16" khớp với số đo: ở lượt 2a, input vô tình ở dạng NHWC
  **fp32**, và không có lợi gì.

---

## Cold start

T_cold đo bởi bench = load weights + `prepare_for_inference` + batch đầu tiên, **trong một process đã
import torch và đã khởi tạo CUDA**. Kết quả 0.10–0.17 s ở mọi lượt, trừ `workers4` (14.9 s vì spawn
worker). Không dùng `torch.compile`, nên không có thời gian compile.

Trong ③, cold start thật của một pod lớn hơn nhiều: kéo image (~2–3 GB vì có CUDA), khởi động
Python + import torch (~3–5 s), khởi tạo CUDA context (~1–2 s), rồi mới đến 0.15 s ở trên. Trong
thiết kế tôi giữ nguyên số đo 0.154 s làm bằng chứng S1, và dùng giả định ~30 s cho cold start của pod.

## Nếu chỉ được sửa một thứ

Cho **inference**: lượt 2 + batch lớn (bỏ PIL trên CPU), vì profile cho thấy dữ liệu và overhead chiếm
phần lớn thời gian. Cho **train** trên máy này: tăng batch (lượt 5), vì profile cho thấy GPU chỉ bận
~8/21 ms mỗi step, tức là nghẽn ở phía CPU dispatch chứ không phải ở tính toán.
