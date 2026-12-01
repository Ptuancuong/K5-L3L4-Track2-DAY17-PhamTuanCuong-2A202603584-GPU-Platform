# LogiX-VN · phân loại ảnh kiện hàng cho 100 trạm phân loại

> **Tóm tắt 30 giây.** Mô hình ResNet-18 ở ① đang chạy cho 1 trạm thí điểm (~3 kiện/s). Mở rộng 100×
> thành 100 trạm cho tải đỉnh **900 kiện/s = 3 600 ảnh/s**. Theo số đo của tôi, **một GPU đã dư sức**
> (X = 19 260 img/s), nên số GPU **không** do thông lượng quyết định mà do **khả năng chịu lỗi (N+1),
> độ trễ và cold start**. Thiết kế: 4 tầng, scale theo **hàng đợi** (② cho thấy policy CPU không bao
> giờ scale), 2 GPU T4 riêng trong giờ làm việc, 1 GPU ban đêm. Chi phí khoảng **$21/ngày ≈ $0.00083
> cho 1 000 kiện**. Phương án rẻ hơn là chạy bằng CPU, chỉ có lợi khi tải dưới **~590 kiện/s**; đó là
> điểm hòa vốn tính từ số đo CPU của chính tôi.

Số máy kiểm: [`design.yaml`](design.yaml) (`python run.py s3 check`: 25/25).
Số tự đo cho ứng dụng: [`measure_serving.json`](measure_serving.json), sinh bởi
[`tools/measure_serving.py`](tools/measure_serving.py). Manifest nằm ở [`manifests/`](manifests/).

---

## 1. Ứng dụng và tải

**Ai dùng, request đi qua đâu.** Mỗi trạm phân loại có các _đường hầm quét_ trên băng chuyền. Khi một
kiện đi qua, **4 camera** (trên + 3 mặt bên) chụp 4 ảnh crop JPEG. Một request = 1 kiện = 4 ảnh. Hệ
thống trả về loại kiện (10 lớp: hàng dễ vỡ, quá khổ, chất lỏng, …) để **bộ gạt (diverter)** đẩy kiện
vào đúng máng.

```
camera ×4 → [gateway] → [preprocess: decode JPEG → uint8 32×32] → [classifier GPU: resize, normalize, ResNet-18 fp16]
          → [result-writer] → Kafka → PLC của diverter  +  DB tra cứu/kiểm toán
```

**Tải (giả định, kèm lý do):**

|                   | Giá trị                                            | Vì sao tôi tin                                                                                                         |
| ----------------- | -------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| Thí điểm hiện tại | 3 kiện/s                                           | 1 trạm × 2 dây chuyền × 1.5 kiện/s (băng chuyền 2 m/s, kiện cách nhau ~1.3 m)                                          |
| 100×              | 100 trạm → **300 kiện/s trung bình 24 h**          | yêu cầu đề bài: 100× người dùng = 100 trạm                                                                             |
| Peak/avg          | **3×** → **λ_peak = 900 kiện/s** (3 600 ảnh/s)     | sóng hàng nhập buổi tối và ngày sale 11.11/12.12                                                                       |
| SLO               | **p95 ≤ 200 ms** từ lúc chụp đến lúc có quyết định | kiện đi 2 m/s, diverter đặt sau camera 1 m → còn 500 ms; dành 200 ms cho đường model, phần còn lại cho mạng WAN và PLC |

**Nếu giả định sai:** nếu peak là 10× thay vì 3× (3 000 kiện/s = 12 000 ảnh/s), tầng GPU cần
`⌈3000/(2400·0.35)⌉ = 4` replica, vẫn nằm trong `maxReplicaCount: 4` của manifest. Nếu ảnh camera lớn hơn
(ví dụ 640×480 thay vì crop 128×128), chi phí decode trên CPU tăng khoảng 20 lần, và **preprocess trở
thành tầng đắt nhất**. Khi đó nên chuyển decode lên GPU (nvJPEG), xem mục 8.

## 2. Nút thắt nằm ở đâu, và tôi biết bằng cách nào

| Bước                                       | Loại                           | Số liệu (nguồn)                                                                                                                                                                                                                                         |
| ------------------------------------------ | ------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Gateway nhận 4 JPEG qua mạng               | **IO-bound**                   | ② W3: async 7.50×, threads 8.02× với n = 8 ([matrix.json](../../results/s2/matrix.json)). Chờ mạng chồng lên nhau được, 1 vCPU async là đủ                                                                                                              |
| Decode JPEG + resize                       | **CPU-bound** (thư viện C)     | tự đo: **0.177 ms/ảnh/core** = 5 644 ảnh/s/core ([measure_serving.json](measure_serving.json))                                                                                                                                                          |
| Phần Python quanh decode (gRPC, điều phối) | CPU-bound, giữ GIL             | ② W1: processes chỉ đạt S(2) = 1.87, S(4) = 3.05, S(8) = 3.01; Amdahl s ≈ 0.20 ([scale_w1_processes.json](../../results/s2/scale_w1_processes.json)) → dùng **2 process sống lâu/pod** (hiệu suất 93 %), scale ngang bằng thêm pod thay vì thêm process |
| ResNet-18                                  | **GPU-bound khi batch đủ lớn** | ① X = **19 260 img/s** ở batch 256 fp16 ([s1.json](../../results/s1.json)); tự đo theo batch: 16 → 5 884, 32 → 12 516, 64 → 22 400 img/s ([measure_serving.json](measure_serving.json))                                                                 |
| Ghi kết quả                                | IO-bound                       | Kafka produce theo lô                                                                                                                                                                                                                                   |

**Điều ① dạy cho thiết kế:** ở batch nhỏ, GPU bị CPU dispatch chặn (profile baseline: GPU bận
8 ms / step 21 ms). Vì vậy tầng GPU **phải gom batch động** (cửa sổ 10 ms). Gửi từng request 4 ảnh
một sẽ chỉ được ~5 900 img/s, bằng một phần ba so với batch 64. Ngoài ra **gửi uint8 32×32 thay vì
float 64×64** sang GPU, nhỏ hơn 16 lần (① OPTIMISE #2).

**Nút thắt thật ở 100×** không phải thông lượng GPU mà là **(a) cold start 30 s so với burst 5 phút**,
và **(b) mất một GPU** khi chỉ có 1–2 cái.

## 3. Sizing

Công thức: `replicas = ⌈λ·share / (X·ρ)⌉`, `L = λ·W`, headroom = `λ·T_cold`. λ = 900 kiện/s, mọi tầng
`share = 1`.

| Tầng             | X (kiện/s/replica) | Nguồn X                                                                                                               |        ρ | replicas peak | min |     W | L = λW | T_cold |   λ·T_cold |
| ---------------- | -----------------: | --------------------------------------------------------------------------------------------------------------------- | -------: | ------------: | --: | ----: | -----: | -----: | ---------: |
| edge-gateway     |                800 | async IO, 1 vCPU (② W3: async ≈ trần n)                                                                               |      0.6 |         **2** |   2 | 15 ms |   13.5 |    5 s |      4 500 |
| preprocess       |                650 | 4 ảnh × 0.177 ms = 0.71 ms/kiện/core → 1 410/s/core; × S(2) = 1.87 → 2 630/s; **chia 4** cho gRPC + Python (giả định) |      0.7 |         **2** |   1 |  5 ms |    4.5 |    8 s |      7 200 |
| classifier (GPU) |              2 400 | 9 600 img/s ÷ 4; 9 600 ≈ 50 % X của ① ≈ số đo batch 32 (12 516) trừ phần xung boost                                   | **0.35** |         **2** |   1 | 30 ms |     27 |   30 s | **27 000** |
| result-writer    |              1 500 | Kafka produce theo lô                                                                                                 |      0.6 |         **1** |   1 | 10 ms |      9 |    5 s |      4 500 |

Kiểm tra lại số học: classifier `⌈900 / (2400·0.35)⌉ = ⌈1.07⌉ = 2`; preprocess
`⌈900 / (650·0.7)⌉ = ⌈1.98⌉ = 2`; gateway `⌈900/480⌉ = 2`; writer `⌈900/900⌉ = 1`.

- **Vì sao ρ = 0.35 cho GPU:** chọn theo **N+1**, không theo thông lượng. Với 2 replica, mỗi cái chạy 37.5 %
  ở peak; mất một cái thì cái còn lại chạy 75 %, vẫn dưới SLO. Đây là cách đổi tiền lấy độ tin cậy.
- **Little's law:** tổng `L` ≈ 13.5 + 4.5 + 27 + 9 = **54 kiện đang trong hệ thống** ở peak. Tổng W ≈ 60 ms,
  cộng ~50 ms mạng WAN từ trạm thì p95 dự kiến ~110–130 ms, nằm trong SLO 200 ms.
- **Headroom `λ·T_cold` của GPU = 900 × 30 = 27 000 kiện** sẽ dồn lại nếu ta _chỉ phản ứng_ sau khi tải
  đến. Đúng như ② cho thấy: cùng một trace, khi T_cold tăng từ 0.15 s lên 40 s thì p95 chờ của policy
  queue tăng từ 0 s lên 22 s. Kết luận: **không scale phản ứng cho tầng GPU trong giờ làm việc**. Giữ
  sẵn 2 replica theo lịch (cron 05:00–23:00, tổng năng lực 4 800 kiện/s = 5.3 × peak), và cho ngày sale
  thì **làm nóng trước** replica thứ 3 từ 23:30.
- **Cold start 30 s** (giả định) so với **0.154 s** đo ở ①: ① đo trong một process đã import torch và đã
  có CUDA context, chỉ gồm load weights + batch đầu. Pod thật còn thêm kéo image ~3 GB (cache trên
  node: ~0 s, node mới: 60–90 s), import torch ~5 s, khởi tạo CUDA ~2 s, warm-up 3 batch.
- **VRAM:** ResNet-18 có 11.7 M tham số × 2 byte (fp16) ≈ 23 MB weights; activation ở batch 256 ảnh 64×64
  dưới 1 GB. Một T4 16 GB dùng chưa tới 10 %. Không có LLM nên không có KV cache.

## 4. Kiến trúc

```mermaid
flowchart LR
  subgraph HUB["100 trạm phân loại (edge)"]
    CAM["4 camera / đường hầm"] --> AGENT["station agent<br/>buffer cục bộ · fallback barcode"]
  end
  AGENT -- "gRPC 4 JPEG/kiện<br/>~14 KB" --> GW
  subgraph K8S["Cụm K8s · namespace logix-sorting"]
    GW["edge-gateway<br/>Deployment · 2 · scale: concurrency"] --> PQ[("hàng đợi<br/>preprocess")]
    PQ --> PRE["preprocess<br/>Deployment · 1–2+ · 2 process/pod<br/>scale: queue_depth"]
    PRE -- "uint8 32×32 (4 ảnh)" --> CQ[("hàng đợi batch<br/>trong server")]
    CQ --> CLS["classifier · T4 dedicated<br/>Deployment · 1–2 (3 ngày sale)<br/>batch động ≤64 / 10 ms · fp16 + channels_last<br/>scale: queue_depth + cron"]
    CLS --> RW["result-writer<br/>Deployment · 1 · scale: queue_depth"]
  end
  RW --> KAFKA[("Kafka")] --> PLC["PLC diverter tại trạm"]
  KAFKA --> DB[("DB kiểm toán")]
  CLS -. "metrics: queue, confidence/trạm" .-> PROM["Prometheus → KEDA, cảnh báo"]
```

| Tầng          | Loại                                | Scale theo                              | Vì sao **không** dùng CPU làm tín hiệu                                                                                                                                                |
| ------------- | ----------------------------------- | --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| edge-gateway  | Deployment                          | concurrency (request đang mở)           | IO-bound: chờ mạng thì CPU thấp dù quá tải (② W3)                                                                                                                                     |
| preprocess    | Deployment                          | độ sâu hàng đợi                         | CPU _có_ phản ánh tải ở tầng này, nhưng hàng đợi phản ứng sớm hơn và dùng chung một kiểu policy                                                                                       |
| classifier    | Deployment (server GPU kiểu Triton) | độ sâu hàng đợi + tốc độ đến + **lịch** | CPU của pod GPU chỉ phản ánh việc dispatch, không phản ánh GPU hay hàng đợi. ② cho thấy policy CPU **không scale lần nào**: p95 chờ 114 s, chi phí 16 951 so với 355 của policy queue |
| result-writer | Deployment                          | độ sâu hàng đợi                         | IO-bound                                                                                                                                                                              |

Chọn **Deployment** thay vì serverless cho tầng GPU vì serverless scale-to-zero sẽ trả cold start 30 s
đúng lúc ca làm việc bắt đầu. Chọn Deployment thay vì KServe InferenceService để đơn giản (một model,
không cần canary routing phức tạp). Canary dùng một Deployment thứ hai nhận 5 % lưu lượng.

## 5. GPU: loại nào, bao nhiêu, chia sẻ thế nào

- **Loại: NVIDIA T4 16 GB** (sm_75, tensor core fp16, 70 W). Đủ cho 9 600 img/s/replica ước tính, rẻ nhất
  trong các GPU cloud có tensor core. Giả định T4 cho thông lượng tương đương RTX 3060 Laptop của tôi
  (bị giới hạn 25 W). **Cần đo lại trên T4 trước khi chốt.** L4 nhanh hơn ~2× nhưng giá ~2×, không cần.
- **Image phải có kernel cho sm_75** (`TORCH_CUDA_ARCH_LIST="7.5;8.6;8.9"`). Đúng bài học ở câu 2 của
  [STACK.md](../s1/STACK.md): image chỉ build cho sm_90 sẽ lỗi `no kernel image` trên T4.
- **Số lượng:** 2 trong giờ làm việc, 1 ban đêm, 3 vào ngày sale. Tối đa 4.
- **Chia sẻ: dedicated** (1 pod = 1 GPU, `nvidia.com/gpu: 1`). Lý do: dù GPU chỉ dùng chưa tới 10 % VRAM,
  tầng này có SLO latency chặt. Time-slicing không cô lập bộ nhớ hay độ trễ, nên một job khác chạy chung
  sẽ làm p95 nhảy. **MIG không có trên T4** (chỉ có ở A100/A30/H100). **MPS** là lựa chọn hợp lý nếu sau
  này muốn chạy thêm model thứ hai (ví dụ OCR nhãn) trên cùng GPU, vì nó cho hai process chạy kernel
  đồng thời. Tôi để làm bước sau, khi có số đo p95 với MPS.
- **Nhiều team dùng chung (Kueue):** team ML retrain model mỗi đêm trên cùng pool GPU.
  `ClusterQueue gpu-pool` có `nominalQuota` 4 T4. `LocalQueue sorting-online` (PriorityClass cao, quota 3)
  và `LocalQueue ml-training` (quota 1, được **mượn** phần quota trống từ 23:00–05:00 khi classifier chỉ
  còn 1 replica). Nếu training đang mượn mà sorting cần GPU (sự cố lúc 4h sáng), Kueue **preempt** job
  training. Job training tự checkpoint mỗi epoch, nên chỉ mất tối đa một epoch.

## 6. Manifest

| File                                                                   | Nội dung                                                                                                                                                                                                                                                                                 |
| ---------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`classifier-deployment.yaml`](manifests/classifier-deployment.yaml)   | Deployment GPU (`nvidia.com/gpu: 1`, tolerations, rải theo zone), **readinessProbe trên `/v2/models/resnet18_parcel/ready`**, chỉ đạt khi weights đã lên GPU và 3 batch warm-up đã chạy. startupProbe cho phép 120 s trên node mới. Kèm Service và PodDisruptionBudget `minAvailable: 1` |
| [`classifier-autoscaling.yaml`](manifests/classifier-autoscaling.yaml) | KEDA ScaledObject: độ sâu hàng đợi, tốc độ đến ở gateway, cron giờ làm việc (2 replica), cron ngày sale (3 replica). Scale-down chậm (cửa sổ 300 s ≫ T_cold), đúng bài học "scale-down vội thì trả cold start lần nữa" ở ②                                                               |
| [`preprocess-deployment.yaml`](manifests/preprocess-deployment.yaml)   | Deployment CPU với 2 process sống lâu (② Amdahl), `OMP_NUM_THREADS=1` (① lượt 2a), KEDA theo hàng đợi                                                                                                                                                                                    |

## 7. Khi nó hỏng (riêng cho ứng dụng này)

| #   | Tình huống                                                                                       | Phát hiện (metric)                                                                                                                                                  | Phản ứng                                                                                                                                                                                                                                |
| --- | ------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | **Ống kính bẩn hoặc đèn hỏng ở MỘT trạm**: ảnh vẫn đến, model vẫn trả lời, nhưng **sai âm thầm** | confidence trung bình (max softmax) **theo trạm** và tỉ lệ kiện có confidence < 0.6, so với baseline 7 ngày của chính trạm đó; cảnh báo khi lệch 3σ kéo dài 10 phút | kiện confidence thấp ở trạm đó chuyển sang làn **phân loại thủ công**; gọi vận hành trạm vệ sinh camera; các trạm khác không bị ảnh hưởng. _Phát hiện sớm:_ chênh lệch giữa 4 camera của cùng một kiện tăng là dấu hiệu một camera hỏng |
| 2   | **Nửa đêm 11.11: tải tăng 3× trong 5 phút**, nhanh hơn cold start GPU 30 s                       | p95 thời gian chờ trong hàng đợi classifier > 50 ms; số request đang mở ở gateway > 2× bình thường                                                                  | **làm nóng trước** bằng cron (3 replica từ 23:30); KEDA scale theo hàng đợi; server tăng max batch 64 → 256 (① cho thấy ~2.2× img/s, đổi lại +5–10 ms latency, vẫn trong SLO)                                                           |
| 3   | **Mất một node GPU** (lỗi Xid, drain node, bị thu hồi)                                           | `DCGM_FI_DEV_XID_ERRORS > 0`; readinessProbe fail; số replica Ready < 2                                                                                             | ρ = 0.35 đã tính cho N+1: replica còn lại gánh ~75 %; PDB `minAvailable: 1` chặn drain đồng thời; pod thay thế Ready sau ~30 s                                                                                                          |
| 4   | **Model mới lên production với label map lệch hoặc tiền xử lý sai**                              | canary 5 %: tỉ lệ **trùng khớp với model hiện tại < 98 %** trên cùng các kiện (đúng ngưỡng guard của bench ①)                                                       | tự rollback canary; diverter không bao giờ nhận kết quả của model lỗi                                                                                                                                                                   |
| 5   | **Mất kết nối WAN giữa trạm và cloud**: diverter không thể chờ                                   | tốc độ request từ một trạm rơi về 0; timeout ở station agent                                                                                                        | station agent chuyển sang **phân loại chỉ bằng barcode**, lưu ảnh cục bộ, gửi lại để kiểm toán khi có mạng                                                                                                                              |

## 8. Chi phí và phương án rẻ hơn

**Giá giả định** (list price on-demand, thay đổi theo vùng): T4 **$0.35/GPU-giờ**, vCPU **$0.04/giờ**.

|                                                             |                 Ngày thường |                       Ngày sale |
| ----------------------------------------------------------- | --------------------------: | ------------------------------: |
| GPU-giờ                                                     | 2 × 18 h + 1 × 6 h = **42** | 2 × 24 h + 1 × 4.5 h = **52.5** |
| Chi phí GPU                                                 |                      $14.70 |                          $18.38 |
| CPU (gateway 2 + preprocess 2×2 + writer 1 = 7 vCPU × 24 h) |                       $6.72 |      ~$8 (preprocess scale lên) |
| **Tổng/ngày**                                               |                 **≈ $21.4** |                         ≈ $26.4 |
| Số kiện/ngày (300/s × 86 400)                               |                      25.9 M |                           ~40 M |
| **$ / 1 000 kiện**                                          |                **$0.00083** |                      ≈ $0.00066 |

**Phương án A (rẻ hơn khi tải thấp): bỏ GPU, chạy ResNet-18 bằng CPU.**
Tự đo trên CPU laptop của tôi: **620 img/s với 4 luồng**, batch 16 mất 25.8 ms
([measure_serving.json](measure_serving.json)). Một pod 4 vCPU xử lý 155 kiện/s; với ρ = 0.6 thì được
93 kiện/s/pod, giá $0.16/pod-giờ.
Phương án GPU (2 T4 + 4 vCPU host mỗi node) ≈ **$1.02/giờ cố định** cho tới 4 800 kiện/s.
Phương án CPU ≈ **$0.16 × λ/93 mỗi giờ**, tăng tuyến tính theo tải.
**Điểm hòa vốn: λ ≈ 1.02 / 0.16 × 93 ≈ 590 kiện/s.**

- Dưới 590 kiện/s (ban đêm, giờ thấp điểm) **CPU rẻ hơn**. Trên 590 kiện/s (peak 900, ngày sale) GPU rẻ hơn,
  và khoảng cách tăng theo tải.
- **Cái giá phải trả:** latency mỗi batch 25.8 ms so với 2.7 ms trên GPU (vẫn trong SLO). Peak cần 10 pod
  thay vì 2, nên nhiều thứ cần quản lý hơn. Số 620 img/s đo trên CPU laptop, chưa đo trên vCPU cloud.
- **Phương án lai (đề xuất tiết kiệm):** ban đêm 23:00–05:00 dùng 1–2 pod CPU thay cho 1 GPU. Tiết kiệm
  6 GPU-giờ × ($0.35 + $0.16 host) − 2 pod × 6 h × $0.16 ≈ **$1.1/ngày (~5 %)**. Ít, nhưng gần như không
  có rủi ro vì tải ban đêm thấp.

**Phương án B: replica GPU thứ hai dùng spot T4 (~$0.11/giờ).** Tiết kiệm (0.35 − 0.11) × 18 h ≈
**$4.3/ngày (~20 %)**. Cái giá: khi spot bị thu hồi thì mất N+1 cho tới khi có node on-demand thay thế
(~2 phút). Chấp nhận được, vì mất N+1 trong 2 phút vẫn còn một replica gánh 75 %.

**Phương án C (đã loại): suy luận tại trạm (Jetson ở mỗi trạm).** 100 × ~$500 = $50 000 đầu tư so với
~$7 800/năm trên cloud, nên **hòa vốn sau ~6.4 năm**, chưa tính bảo trì 100 thiết bị. Không đáng ở tải này.
Chỉ đáng nếu mạng WAN là vấn đề lớn (failure #5 xảy ra thường xuyên).
