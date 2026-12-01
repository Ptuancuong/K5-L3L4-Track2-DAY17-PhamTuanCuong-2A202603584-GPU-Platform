# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- Họ và tên: Phạm Tuấn Cường
- MSSV: 2A202603584
- Lớp: _(điền)_
- Email: _(điền)_
- Link repo bài nộp: https://github.com/Ptuancuong/K5-L3L4-Track2-DAY17-PhamTuanCuong-2A202603584-GPU-Platform
- Ngày học Day17 theo lịch lớp: _(điền)_
- Môi trường S1 và laptop S2: cùng một laptop Windows 11, 16 luồng CPU, Python 3.14.3.
  S1 chạy trên **GPU local NVIDIA GeForce RTX 3060 Laptop (6 GB, sm_86)**, driver 621.40,
  PyTorch 2.14.1+cu130 (venv riêng). S2/S3 chạy trên CPU của cùng máy.
- Nguồn S1: **số đo GPU của chính tôi**, không dùng fixture. [`results/s1.json`](../../results/s1.json) có `valid: true`.

## 2. Tóm tắt cách làm

1. **CP1.** Tạo `submission/student.txt`, cài PyTorch bản CUDA, chạy `check env`, `check local` và `s1 data`.
   Ổ C: hết chỗ khi cài lần đầu nên venv được đặt trên ổ D:.
2. **CP2 (S1).** Đo baseline và profile trước khi sửa. Profile cho thấy GPU chỉ bận ~8 ms trong mỗi step
   21 ms, nên nút thắt là CPU (PIL tiền xử lý từng ảnh, và overhead dispatch kernel ở batch 16). Sau đó
   đo 7 lượt, mỗi lượt sửa đúng một thứ, và chạy lại lượt cuối để đo độ nhiễu.
3. **CP3 (S2).** Viết dự đoán trước khi đo, rồi chạy matrix với starter (8/12 ô, bằng chứng lỗi
   pickle/async). Sửa `executors.py` và `demo_spawn.py`, chạy lại được 12/12 ô, rồi đo đường scaling W1
   và fit Amdahl.
4. **CP4 (S2).** Sửa 2 lỗi shard. Viết `policy_queue`, chỉnh tham số trên 40 seed không công khai, chạy
   hai policy với T_cold của S1, rồi export.
5. **CP5 (S3).** Thiết kế mở rộng chính model ở S1 lên 100 trạm phân loại. Tự đo thêm thông lượng theo
   batch, chi phí decode JPEG và suy luận bằng CPU để sizing và tính điểm hòa vốn.

Tất cả checkpoint đều hoàn thành. Giới hạn bằng chứng: GPU laptop bị giới hạn công suất 25 W nên số
đo dao động khoảng 20 % giữa các lượt (xem OPTIMISE). Throughput trên T4 trong S3 là giả định, chưa đo.

## 3. Kết quả và bằng chứng

### S1 — GPU

- [STACK.md](../../submission/s1/STACK.md) · [OPTIMISE.md](../../submission/s1/OPTIMISE.md) · [s1.json](../../results/s1.json)
- Môi trường: [`results/env.json`](../../results/env.json). Profile: [`profile_baseline_summary.json`](../../results/s1/profile_baseline_summary.json)
  (chờ dữ liệu 4.3 ms, move+compute 16.6 ms mỗi step).
- Tag: `baseline` → `workers4` (hoàn tác) → `gpu_preproc` → `infer_batch256` → `amp` → `train_batch64` →
  `no_item_sync` → `channels_last` → `channels_last_rep` (chạy lại). Raw: `results/s1/bench_<tag>.json`.
  Code của từng tag: [`submission/s1/versions/`](../../submission/s1/versions/), sha khớp `config.pipeline_sha`.
- **Lượt export: `channels_last_rep`**, X = **19 260 img/s** (7.0× baseline 2 735), p95 12.3 ms/batch 256,
  T_cold 0.154 s, agreement 0.996. Train 3 281 img/s (2.85×), loss tail 1.659 < 1.886.
- **Thay đổi không giúp ích:** `workers4` làm infer chậm 24× (112 img/s) và cold start lên 14.9 s, vì trên
  Windows mỗi lần lặp DataLoader lại spawn 4 process, mỗi process import lại torch. Ngoài ra `amp` không
  tăng tốc train (1 176 → 1 180) vì train bị chặn ở CPU dispatch, và `no_item_sync` chỉ +13 % (trong biên độ
  nhiễu) vì GradScaler vẫn đồng bộ CPU–GPU ở mỗi step.

### S2 — Cụm worker

- [Dự đoán ban đầu](../../submission/s2/predictions.yaml) · [FINDINGS.md](../../submission/s2/FINDINGS.md) · [s2.json](../../results/s2.json)
- Dự đoán được ghi trước mọi phép đo: `matrix.json` có `predictions_mtime` < `time`. Do link bài công bố muộn,
  toàn bộ bài được commit trong một lần cuối, nên lịch sử commit không thể hiện mốc dự đoán riêng.
- Spawn: `python run.py s2 spawn` chạy sạch. Matrix starter: [`matrix_starter.json`](../../results/s2/matrix_starter.json) (8/12);
  sau khi sửa: [`matrix.json`](../../results/s2/matrix.json) (12/12).
- Scaling: [`scale_w1_processes.json`](../../results/s2/scale_w1_processes.json): S(2,4,8) = 1.87 / 3.05 / 3.01, Amdahl **s ≈ 0.20**.
- Shard: [`shard.json`](../../results/s2/shard.json): 6 000/6 000 đúng một lần, lệch tải 1.03×.
- Policy: CPU p95 chờ 114 s, chi phí 16 951, không scale lần nào; queue p95 0 s, chi phí 355.
  Trên seed công khai, chi phí bằng 0.46–0.76× policy tham chiếu.

### S3 — Thiết kế scale

- [design.yaml](../../submission/s3/design.yaml) · [DESIGN.md](../../submission/s3/DESIGN.md) · số tự đo [measure_serving.json](../../submission/s3/measure_serving.json)
  (script [tools/measure_serving.py](../../submission/s3/tools/measure_serving.py))
- Manifest: [classifier-deployment.yaml](../../submission/s3/manifests/classifier-deployment.yaml),
  [classifier-autoscaling.yaml](../../submission/s3/manifests/classifier-autoscaling.yaml),
  [preprocess-deployment.yaml](../../submission/s3/manifests/preprocess-deployment.yaml)
- Ứng dụng: phân loại ảnh kiện hàng LogiX-VN cho 100 trạm (dùng lại model ở S1). Tám câu hỏi tương ứng
  mục 1–8 của DESIGN.md. `s3 check` đạt 25/25.
- Không làm bonus.

## 4. Quyết định kỹ thuật

- **Export lượt chạy lại (19 260) thay vì lượt tốt nhất (23 811 img/s).** Cùng một code mà hai lượt lệch
  nhau khoảng 20 % do xung GPU, nên tôi dùng số thấp hơn để sizing ở S3 không bị lạc quan.
- **Dữ liệu nằm trong VRAM.** Lần thử đầu tiên của `gpu_preproc` index dữ liệu trên CPU và chậm hơn
  baseline (697 img/s). Profile cho thấy pool OpenMP tranh CPU với luồng dispatch. Lượt này được giữ
  nguyên ở `results/s1/attempts/`.
- **Policy queue:** ρ = 0.6, xả backlog trong 5 s, giữ scale-down trong 0.5·T_cold. Tham số chọn trên seed
  2000–2039, không tối ưu theo seed công khai.
- **S3:** ρ = 0.35 cho tầng GPU để có N+1. Lịch làm nóng trước cho ngày sale, vì λ·T_cold = 27 000 kiện.

**Con số tôi bảo vệ trong vấn đáp: X = 19 260 img/s** ([s1.json](../../results/s1.json)).

- Cách đo: bench frozen, pass 2, gồm 2 000 ảnh test chia batch 256, đồng bộ GPU trước mỗi lần đọc đồng hồ.
  X = tổng số ảnh / tổng thời gian (img/s).
- Batch 16 → X giảm khoảng 3–4× (đo được 5 884 img/s), vì overhead launch kernel chiếm phần lớn.
- Bỏ fp16 → giảm ~1.4× (lượt `amp`). Bỏ channels_last → giảm ~1.4–1.7×.
- Trên GPU không bị giới hạn 25 W, X sẽ cao hơn. Trong S3, nếu X giảm một nửa thì classifier vẫn cần
  `⌈900/(1200·0.35)⌉ = 3` replica.

## 5. Khó khăn và cách xử lý

| Lỗi / dấu hiệu                                                  | Xử lý                                                                                         | Kiểm tra lại                         |
| --------------------------------------------------------------- | --------------------------------------------------------------------------------------------- | ------------------------------------ |
| PyTorch là bản CPU, `cuda.is_available() = False`               | Cài wheel `cu130` vào venv riêng                                                              | `check env` ✓ GPU                    |
| Cài lần đầu báo `No space left on device` (ổ C: chỉ còn 1.9 GB) | Đặt venv, thư mục tạm và cache pip trên ổ D:                                                  | Cài được torch 2.14.1+cu130          |
| Tải CIFAR-10 rất chậm (~1 MB/phút)                              | Để tải nền, làm S2 trong lúc chờ                                                              | `data/cifar10k.npz` 34.7 MB          |
| `gpu_preproc` lần 1 chậm hơn baseline                           | Profile, thử A/B 3 biến thể, đưa dữ liệu vào VRAM                                             | 1 301 img/s train, 5 610 img/s infer |
| Số đo dao động mạnh (cùng code: 14 052 và 19 941 img/s)         | Phát hiện giới hạn công suất 25 W; chạy lại tag cuối, export số thấp hơn                      | 23 811 và 19 260                     |
| `PicklingError` với lambda, `demo_spawn` → `BrokenProcessPool`  | Truyền hàm module-level với `zip(*tasks)`; đặt code tạo pool dưới `if __name__ == "__main__"` | matrix 12/12, spawn ✓                |

## 6. Tự đánh giá

- CP1–CP5 hoàn thành. `python run.py status` 14/14. `python run.py s3 check` 25/25.
  `python run.py grade` **67/67 điểm script (ước tính)**, không có cảnh báo FROZEN.
- Điểm script chỉ là ước tính: ngưỡng GPU chưa được hiệu chuẩn, và lượt chấm chính thức dùng seed ẩn.
  33 điểm TA (giải thích, thiết kế, vấn đáp) chưa được chấm.
- Mục chưa đạt hoặc cần lưu ý: lịch sử commit gộp một lần cuối thay vì theo từng mốc; throughput trên T4
  và cold start 30 s trong S3 là giả định.
- **Công cụ AI:** Claude Code (Anthropic), dùng trong suốt bài. AI hỗ trợ sửa code S1/S2, chạy lệnh đo,
  phân tích profile, và soạn nháp các file STACK, OPTIMISE, FINDINGS, DESIGN, design.yaml, manifest và báo
  cáo này. Mọi số đo đều do các lệnh của repo sinh ra trên máy của tôi; không có số nào nhập tay. Tôi đã
  đọc lại và chịu trách nhiệm về nội dung.

## 7. Tài liệu tham khảo

- CIFAR-10 (Krizhevsky, 2009), tải qua `torchvision.datasets.CIFAR10` bằng `python run.py s1 data`.
- Tài liệu PyTorch: [AMP](https://pytorch.org/docs/stable/amp.html), [channels_last](https://pytorch.org/tutorials/intermediate/memory_format_tutorial.html),
  [multiprocessing best practices](https://pytorch.org/docs/stable/notes/multiprocessing.html).
- Python docs: [`concurrent.futures`](https://docs.python.org/3/library/concurrent.futures.html), [`asyncio.Semaphore`](https://docs.python.org/3/library/asyncio-sync.html),
  [`PYTHONHASHSEED`](https://docs.python.org/3/using/cmdline.html#envvar-PYTHONHASHSEED).
- [KEDA scalers](https://keda.sh/docs/latest/scalers/) (prometheus, cron), [Kueue](https://kueue.sigs.k8s.io/), NVIDIA CUDA compatibility guide.
- Giá GPU/vCPU trong S3 là giá list on-demand tham khảo, ghi rõ là giả định.
