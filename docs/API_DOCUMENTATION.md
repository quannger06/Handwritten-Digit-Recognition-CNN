# API cục bộ

Base URL mặc định là `http://127.0.0.1:8000`. Trang [Swagger UI](http://127.0.0.1:8000/docs) dùng asset cục bộ, có schema OpenAPI tại `/openapi.json`. Các trang HTML là `/`, `/architecture`, `/statistics`, `/history`, `/about`.

| Method | Path | Đầu vào hoặc kết quả |
|---|---|---|
| GET | `/api/health` | `model_ready`, `status`; HTTP 200 cho phép UI hiển thị cả trạng thái thiếu model |
| POST | `/api/predict` | Multipart `file` PNG/JPEG, `source=upload` (mặc định) hoặc `canvas`; trả dự đoán và ghi lịch sử |
| POST | `/api/feature-maps` | Multipart `file`; trả hai block với channels, width, height, ảnh PNG base64 |
| GET | `/api/model-info` | Kiến trúc, shape và số tham số; metadata huấn luyện khi checkpoint và model_info khớp |
| GET | `/api/metrics` | `evaluated`, `status`, `evaluation`, `dataset`; evaluation trống khi chưa có kết quả hợp lệ |
| GET | `/api/training-history` | `epochs` là mảng theo epoch, gồm train/val loss, accuracy, learning rate, thời gian |
| GET | `/api/history` | `page`, `size` (1–100), `digit` (0–9), `search`, `sort`; trả items, total và summary |
| DELETE | `/api/history/{id}` | Tổng số bản ghi bị xóa; trả 404 nếu ID không tồn tại |
| DELETE | `/api/history?confirm=true` | Xóa toàn bộ sau xác nhận; thiếu xác nhận trả 400 |

## Thử trực tiếp bằng PowerShell

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/health
curl.exe -F "file=@digit.png" -F "source=upload" http://127.0.0.1:8000/api/predict
Invoke-RestMethod 'http://127.0.0.1:8000/api/history?digit=7&sort=confidence&page=1&size=10'
```

Thay `digit.png` bằng ảnh hiện có. `sort` nhận newest, oldest, confidence, digit hoặc fastest. Trường summary tổng hợp toàn bộ lịch sử gồm count, average_confidence (null nếu chưa có bản ghi) và mười digit_counts; total áp dụng cho bộ lọc hiện tại.

## Hợp đồng dự đoán

- `prediction` là số nguyên từ 0 đến 9; `probabilities[i]` là softmax cho lớp i. Mảng dài 10, tổng xấp xỉ 1. `confidence` bằng giá trị của lớp đã chọn.
- `low_confidence` báo điểm dưới 0,75. Confidence chưa được hiệu chuẩn bằng một bộ dữ liệu độc lập.
- `inference_time_ms` chỉ đo lượt truyền qua CNN, `preprocessing_time_ms` đo việc giải mã và chuẩn hóa. Cả hai loại trừ thời gian truyền qua HTTP, tạo preview và ghi SQLite.
- `previews` gồm original, grayscale, cropped, final dưới dạng data URL PNG. `id` liên kết kết quả với hàng trong SQLite, thời gian lưu UTC.
- API đọc trực tiếp từ tệp tải lên, không đặt trần số byte. Ảnh vượt 12 megapixel trả 413. Tệp không nhận diện được hoặc sai định dạng trả 415. Ảnh trống, ảnh giải mã lỗi hoặc input sai schema trả 422. Thiếu checkpoint hợp lệ trả 503. Chi tiết nằm ở trường `detail`.
