# Luật làm bài · Lab 17

## Hình thức và liêm chính

Đây là **bài cá nhân**. Bạn có thể trao đổi khái niệm và cách đọc lỗi; code, số đo, dự đoán, phân tích và thiết kế nộp phải phản ánh phần việc bạn tự làm và tự giải thích được. Không sao chép bài, nhận bài làm thay hoặc nộp kết quả của máy người khác. Ghi nguồn khi tham khảo code, dữ liệu, tài liệu bên ngoài.

## AI và công cụ

Được dùng công cụ AI để hỏi khái niệm, đọc lỗi hoặc nhận gợi ý cách viết code. Ghi công cụ cùng mục đích sử dụng trong báo cáo cá nhân.

## Đo trước, sửa sau và giữ bằng chứng

- Đo baseline và profile trước khi tối ưu; mỗi lượt thay một yếu tố, đặt tag rõ ràng, ghi nút thắt trước khi sửa rồi đo lại.
- Dự đoán S2: lưu và commit `submission/s2/predictions.yaml` trước matrix. Dự đoán sai không bị trừ điểm; sửa dự đoán sau khi đo bị trừ theo rubric.
- JSON kết quả do lệnh tạo ra, giữ nguyên số đo, dấu thời gian và thông tin nguồn. Không sửa tay hoặc bịa số. Fixture dự phòng chỉ dùng theo [docs/setup.md](docs/setup.md), phải khai rõ và không nhận là số đo của mình.
- Commit theo mốc, ví dụ `S1: baseline`, `S1: amp`, `S2: predictions`. Lịch sử commit là một phần bằng chứng; giữ phiên bản code tương ứng các tag đo.
- Dùng cùng MSSV trong `submission/student.txt` trên GPU và laptop. Không đổi MSSV hoặc hard-code theo seed công khai để tối ưu điểm chấm.

## Phạm vi chỉnh sửa và FROZEN

Sửa code tại `lab/s1/pipeline.py`, `lab/s2/executors.py`, `lab/s2/demo_spawn.py`, `lab/s2/shard.py`, hàm `policy_queue` trong `lab/s2/policy.py`. Giữ contract tên hàm, start method `spawn` và policy CPU tham chiếu. Tạo sản phẩm của mình trong `submission/`, báo cáo trong `report/individual/`.

Danh sách file khóa chính xác nằm trong [FROZEN.sha256](FROZEN.sha256), gồm helpers, benchmark, chuẩn bị dữ liệu, workload, harness đo, cluster, simulation, trace, shard runner, spawn checker, S3 checker và các file grader được liệt kê. Không sửa file khóa, manifest hash, `run.py`, CLI/console trong `src/` hoặc hạ tầng chấm để thay đổi phép đo/điểm. Cảnh báo FROZEN phải được xử lý trước khi nộp; vi phạm FROZEN bị 0 toàn bài theo [RUBRIC.md](RUBRIC.md).

Repo dùng ký tự xuống dòng LF qua `.gitattributes` để hash giống nhau trên Windows và Linux. Nếu gặp cảnh báo sau khi copy file hoặc đổi môi trường, kiểm tra line ending và báo TA; không sửa `FROZEN.sha256` để hợp thức hóa thay đổi.

## Vấn đáp và cách chấm

TA vấn đáp **2 phút**, chọn một con số bất kỳ và hỏi nguồn, đơn vị, tác động khi thay đổi điều kiện đầu vào. Nếu bạn không trả lời được, phần chứa con số đó bị chấm 0. `python run.py grade` chỉ ước tính điểm script; điểm chính thức có seed ẩn, máy sạch và phần TA theo [RUBRIC.md](RUBRIC.md).

## Secret, API key và dữ liệu

Không commit API key, password, token, file `.env` hoặc dữ liệu nhạy cảm vào repo, notebook, log hay ảnh chụp. Lab core không yêu cầu API key. Nếu ứng dụng tự chọn dùng dịch vụ ngoài, giữ secret trong môi trường chạy; chỉ đưa tên biến và giá trị minh họa không nhạy cảm vào `.env.example` nếu cần. Kiểm tra cả diff và output notebook trước khi push.

## Deadline, nộp muộn và sửa sau hạn

Theo [SUBMISSION.md](SUBMISSION.md), lab sáng nộp trước **23:59 GMT+7 ngày học Day17**; 12:45–13:00 là mốc kiểm tra tiến độ trong buổi. Nếu có gia hạn được coach thông báo, áp dụng mốc gia hạn đó.

Nộp muộn có thể bị trừ điểm theo thông báo của coach/LMS. Hai nguồn quy ước không ấn định một mức phần trăm chung, nên repo này không tự đặt mức phạt. Nếu gặp lỗi kỹ thuật, báo coach/TA kèm thời điểm, thông báo lỗi, bằng chứng và commit liên quan; lỗi kỹ thuật không tự động gia hạn.

Sau deadline, giữ commit đã nộp làm mốc đối chiếu. Khi bổ sung hoặc sửa bài, ghi rõ commit và báo coach/TA; việc cập nhật link/commit được chấm và mức trừ áp dụng theo thông báo của lớp. Không sửa lịch sử đo hoặc dự đoán để che việc thay đổi sau hạn.
