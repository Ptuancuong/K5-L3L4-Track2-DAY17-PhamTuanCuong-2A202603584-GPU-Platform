# S2 · Findings — một cụm trên laptop

Máy đo: laptop Windows 11, Python 3.14.3 (bản có GIL), 16 luồng CPU, start method `spawn`.
`n_workers = 8` (bằng gợi ý `min(8, cpu_count)` của `check local`).
Dự đoán ở [`predictions.yaml`](predictions.yaml) được viết **trước** mọi phép đo; file không sửa sau đó
(`matrix.json` ghi `predictions_mtime` < `time`).

## 1. Dự đoán so với số đo (speed-up so với tuần tự, n = 8)

Nguồn: [`results/s2/matrix.json`](../../results/s2/matrix.json) (sau khi sửa code).
Lần chạy đầu với starter được giữ ở [`results/s2/matrix_starter.json`](../../results/s2/matrix_starter.json):
chỉ 8/12 ô chạy được, 3 ô `processes` báo `PicklingError: Can't pickle local object <lambda>`, ô `w3/async`
báo `NotImplementedError`.

| Ô            | Dự đoán |   Đo được | Thời gian (s) | Đúng/sai               |
| ------------ | ------: | --------: | ------------: | ---------------------- |
| W1 threads   |    1.0× | **1.08×** |          1.79 | đúng                   |
| W1 processes |    4.0× | **1.96×** |          0.99 | **sai** (quá lạc quan) |
| W1 async     |    1.0× | **1.05×** |          1.85 | đúng                   |
| W2 threads   |    5.0× | **7.50×** |          0.21 | **sai** (quá bi quan)  |
| W2 processes |    4.0× | **2.23×** |          0.70 | **sai** (quá lạc quan) |
| W2 async     |    1.0× | **1.01×** |          1.53 | đúng                   |
| W3 threads   |    7.5× | **8.02×** |          0.87 | đúng                   |
| W3 processes |    6.0× | **5.15×** |          1.35 | gần đúng               |
| W3 async     |    7.5× | **7.50×** |          0.93 | đúng                   |

Thời gian tuần tự: W1 1.93 s (16 task, ~0.12 s/task), W2 1.55 s (16 task, ~0.10 s/task), W3 6.96 s (96 × ~72 ms).

### Giải thích các ô đoán sai

- **W1 processes: 1.96× thay vì 4×.** Tôi đánh giá thấp chi phí cố định. Tổng việc chỉ 1.93 s, chia
  cho 8 process lý tưởng còn 0.24 s. Nhưng `spawn` phải khởi động 8 interpreter mới, import lại
  `lab.s2.workloads`, rồi pickle task và kết quả qua pipe. Riêng phần này tốn khoảng 0.5–0.7 s,
  lớn hơn cả phần tính. Việc càng nhỏ thì chi phí khởi động càng chiếm tỉ lệ lớn. Đường scaling ở
  mục 2 cho thấy rõ điều này.
- **W2 threads: 7.50× thay vì 5×.** `hashlib.sha256.update()` nhả GIL khi buffer > 2 KiB, mỗi lần
  update là 1 MB nên gần như toàn bộ thời gian chạy ngoài GIL. Máy có 16 luồng, 8 thread chạy song
  song thật, không phải trả chi phí spawn hay pickle. Tôi đã trừ hao quá nhiều cho tranh chấp GIL.
- **W2 processes: 2.23× thay vì 4×.** Giống W1, việc mỗi task chỉ ~0.1 s, còn spawn 8 process tốn
  ~0.5 s. Với W2, threads rõ ràng là lựa chọn đúng: cùng song song thật nhưng không tốn khởi động.
- **W3 processes: 5.15× (dự đoán 6×).** Gần đúng. Phần chờ mạng vẫn chồng lên nhau được, nhưng
  thêm ~0.5 s spawn trên tổng 0.87 s nên mất khoảng 1/3 lợi ích.

### Bài học chọn cách chạy

| Loại việc                  | Nên dùng                       | Lý do (theo số đo)                                                              |
| -------------------------- | ------------------------------ | ------------------------------------------------------------------------------- |
| Python thuần, giữ GIL (W1) | processes, và việc phải đủ lớn | threads/async ≈ 1× vì GIL; processes chỉ có lợi khi phần tính ≫ thời gian spawn |
| Thư viện C nhả GIL (W2)    | threads                        | 7.5× mà không tốn chi phí spawn                                                 |
| IO (W3)                    | async hoặc threads             | 7.5–8× ≈ trần n = 8; async dùng 1 thread, rẻ nhất khi cần hàng nghìn kết nối    |

Async với việc CPU (W1/W2 async ≈ 1×) là cạm bẫy: coroutine không bao giờ `await` nên event loop
chạy tuần tự.

## 2. Định luật Amdahl cho W1 · processes

Nguồn: [`results/s2/scale_w1_processes.json`](../../results/s2/scale_w1_processes.json).

|   n | thời gian (s) | S(n) | hiệu suất S/n | `s` suy ra từ riêng điểm này |
| --: | ------------: | ---: | ------------: | ---------------------------: |
|   1 |          2.26 | 1.00 |         100 % |                            – |
|   2 |          1.21 | 1.87 |          93 % |                        0.071 |
|   4 |          0.74 | 3.05 |          76 % |                        0.104 |
|   8 |          0.75 | 3.01 |          38 % |                        0.237 |

Fit bình phương tối thiểu `S(n) = 1 / (s + (1−s)/n)` trên cả 4 điểm cho **s ≈ 0.20**, tức khoảng 20 %
thời gian chạy hành xử như phần tuần tự. Theo Amdahl, trần speed-up là `1/s ≈ 5×` dù có vô hạn core.

Điều số liệu nói thêm: `s` suy ra từ từng điểm **tăng theo n** (0.07 → 0.10 → 0.24). Amdahl thuần giả
định `s` là hằng số. Ở đây phần "tuần tự" lớn dần vì:

1. **Chi phí spawn tỉ lệ với n**: mỗi process thêm một lần khởi động interpreter và import, đây là
   chi phí tuần tự ở phía process cha.
2. **Lượng tử hóa công việc**: 16 task chia cho 8 process thì mỗi process chỉ có 2 task. Không có
   gì để chia thêm, nên n = 8 không nhanh hơn n = 4.

Áp dụng cho ③: nếu tiền xử lý Python thuần chiếm ~0.1 s/request, nên dùng một **pool process
sống lâu** (khởi động một lần, không spawn theo request) với khoảng 4 process/pod. Hiệu suất rơi
từ 76 % xuống 38 % khi lên 8, nên scale ngang thêm pod hiệu quả hơn tăng process trong một pod.

## 3. Chia dữ liệu (shard)

Nguồn: [`results/s2/shard.json`](../../results/s2/shard.json). Code: [`lab/s2/shard.py`](../../lab/s2/shard.py).

|                | đúng 1 lần | trùng |   mất |  lệch tải |
| -------------- | ---------: | ----: | ----: | --------: |
| Starter, lần 1 |       5097 |   341 |   562 |     3.06× |
| Starter, lần 2 |       3333 |  2389 |   278 |     3.25× |
| Sau khi sửa    |   **6000** | **0** | **0** | **1.03×** |

(Hai lần chạy starter là thử nghiệm trước khi sửa, in ra terminal, không lưu thành file JSON.)
Hai lỗi riêng biệt:

1. **Hash không ổn định giữa các process.** `hash(str)` của Python có salt ngẫu nhiên cho mỗi
   interpreter (`PYTHONHASHSEED`). Dưới `spawn`, mỗi worker là một interpreter mới, nên cùng một
   kiện có thể được 2 worker nhận (trùng) hoặc không worker nào nhận (mất). Kết quả còn đổi giữa
   các lần chạy, như hai dòng starter ở trên. Lỗi này không xuất hiện nếu các worker là thread chung
   bộ nhớ. Sửa: `hashlib.blake2b` trên nội dung key, cho cùng kết quả ở mọi process và mọi máy.
2. **Khóa chia bị lệch.** Chia theo kho (`HCM` chiếm 9/20 = 45 % số kiện) thì dù hash tốt, một
   worker vẫn gánh khoảng 1.8× mức trung bình. Sửa: dùng toàn bộ mã kiện (duy nhất cho mỗi kiện)
   làm key, nên lệch tải còn 1.03×.

## 4. Autoscale: policy CPU (A) so với policy hàng đợi (B)

Nguồn: [`results/s2/autoscale_cpu_sim.json`](../../results/s2/autoscale_cpu_sim.json),
[`results/s2/autoscale_queue_sim.json`](../../results/s2/autoscale_queue_sim.json). Code:
[`lab/s2/policy.py`](../../lab/s2/policy.py). Trace seed 1845 (sinh từ MSSV), 90 s tải, `capacity` = 8 việc/s/worker.
T_cold = 0.154 s lấy từ [`results/s1.json`](../../results/s1.json).

### Kết quả chạy chính thức (T_cold = 0.154 s từ S1)

|                                    | A · CPU (kiểu HPA) | B · hàng đợi (của tôi) |
| ---------------------------------- | -----------------: | ---------------------: |
| p95 thời gian chờ                  |          **114 s** |                **0 s** |
| Tỉ lệ vi phạm SLO 2 s              |             89.7 % |                    0 % |
| Worker-giây                        |                197 |                    355 |
| Task-giây trễ quá SLO              |             83 768 |                      0 |
| **Chi phí** = worker-s + 0.2 × trễ |         **16 951** |                **355** |
| Số lần đổi quy mô                  |                  0 |                     11 |

**Policy A không bao giờ scale.** Việc ở đây là IO-bound: worker bận 100 % chỉ dùng khoảng 15 % CPU
(`CPU_PER_BUSY = 0.15`), luôn dưới target 60 %. Công thức HPA `ceil(current × 0.15/0.6)` vì vậy luôn
muốn **giảm** worker. A giữ 1 worker suốt 90 s trong khi tải đỉnh 40–70 việc/s gấp 5–9 lần sức của
1 worker. Hàng đợi phình ra, và sau khi tải dừng, worker đó còn phải xả backlog thêm khoảng 100 s.
A trả ít worker-giây nhất (197) nhưng tổng chi phí gấp **48×** B, vì khách phải chờ.

**Policy B** đọc thẳng tín hiệu công việc: `λ ≈ served + Δwaiting/5 s`, cần
`λ/(8·0.6) + waiting/(8·5)` worker. Worker đang khởi động đã nằm trong `ready + starting` nên không bị
đếm thiếu hay đếm hai lần. Scale-down chỉ xuống mức khuyến nghị cao nhất trong 0.5·T_cold giây gần
nhất.

### Độ nhạy theo cold start (cùng seed 1845, chạy `sim.replay` trong script nháp, không ghi đè kết quả)

T_cold 0.154 s của tôi là cold start **trong một process đã khởi động sẵn** (load weights, đưa lên GPU,
batch đầu). Một pod thật còn phải kéo image, khởi tạo CUDA context và import torch, nên grader thử
T_cold từ 10 đến 40 s:

| T_cold | A: p95 / chi phí | B: p95 / worker-s / trễ / chi phí | B rẻ hơn A |
| -----: | ---------------: | --------------------------------: | ---------: |
| 0.15 s |   114 s / 16 951 |           0 s / 355 / 0 / **355** |        48× |
|   10 s |   114 s / 16 951 |           2 s / 495 / 0 / **495** |        34× |
|   20 s |   114 s / 16 951 |     5 s / 645 / 2 236 / **1 092** |        16× |
|   40 s |   114 s / 16 951 |   22 s / 965 / 19 465 / **4 858** |       3.5× |

Cold start càng dài thì B càng tốn, theo hai cách. Worker mới tốn tiền suốt T_cold giây mà chưa phục
vụ (worker-giây 355 → 965). Đợt burst 8–15 s lại ngắn hơn cold start, nên đến khi worker Ready thì
hàng đợi đã dồn (p95 0 → 22 s). Đây chính là `λ·T_cold` headroom dùng ở ③: muốn giữ SLO khi
T_cold dài thì phải **giữ sẵn worker** (min replicas cao hơn) thay vì chờ phản ứng.

Trên 6 cặp seed/T_cold công khai của grader, chi phí B bằng 0.46–0.76× policy tham chiếu và luôn
thấp hơn A (`python run.py grade`). Tham số (ρ = 0.6, xả backlog trong 5 s, giữ 0.5·T_cold) được
chọn bằng lưới tìm kiếm trên **40 seed khác** (2000–2039) × T_cold {10, 20, 30, 40}, không tối ưu
theo seed công khai.
