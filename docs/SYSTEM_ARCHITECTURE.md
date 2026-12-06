# Kiến trúc hệ thống

```mermaid
flowchart TD
    A[Torchvision MNIST train 60000] --> B[Fixed split]
    B --> C[54000 training]
    B --> D[6000 validation]
    C --> E[Adam training with and without augmentation]
    D --> F[Select best epoch and configuration]
    E --> F
    F --> G[best_model.pth]
    G --> H[Official test evaluation]
    T[MNIST test 10000] --> H
    H --> I[JSON CSV and PNG]
    I --> J[Statistics page]
    K[Canvas or uploaded image] --> L[FastAPI and libvips]
    L --> M[28 by 28 normalized tensor]
    G --> N[DigitCNN on CPU]
    M --> N
    N --> O[Logits and softmax]
    O --> P[Result and previews]
    O --> Q[SQLite history]
```

## Huấn luyện và bàn giao

Sơ đồ trên mô tả luồng huấn luyện và ứng dụng FastAPI cục bộ. Bản GitHub Pages tải trọng số float32 đã xuất từ cùng checkpoint, dùng Canvas để xử lý ảnh, chạy CNN bằng JavaScript và ghi lịch sử vào IndexedDB của trình duyệt. Ở chế độ trực tuyến này, ảnh được xử lý ngay trên thiết bị của người dùng.

`src/dataset.py` đọc dữ liệu thật và tạo hai Subset từ cùng một hoán vị. Training loader xáo trộn theo generator riêng. Training và validation cùng chuẩn hóa. Chỉ cấu hình augmented mới biến đổi hình học ngẫu nhiên trong vòng huấn luyện. Tệp `split_indices.npz` lưu toàn bộ chỉ số. `last_model.pth` giữ Adam, RNG và lịch sử để tiếp tục ở ranh giới epoch. Pipeline so sánh ứng viên trước khi gọi evaluator.

## Mạng và yêu cầu HTTP

Hai khối Conv–ReLU–Pool biến tensor 1×28×28 thành 32×7×7. Phần classifier biến vector 1.568 chiều thành 64 rồi 10 logits. Sơ đồ và kích thước từng lớp được trang Architecture dựng bằng một lượt truyền qua chính các layer PyTorch.

Jinja2 trả HTML, JavaScript quản lý nét bút theo tọa độ chuẩn hóa. Canvas được gửi dưới dạng PNG có alpha, upload được gửi dưới dạng multipart. FastAPI kiểm tra định dạng từ nội dung tệp. libvips đọc ảnh từ luồng, áp dụng hướng EXIF và thu nhỏ theo tỉ lệ. Pillow và NumPy xử lý độ trong suốt, cực tính nền, vùng nét và tâm khối lượng. Preview được tạo từ chính những ảnh trung gian đó. Suy luận dùng `eval()`, `inference_mode()` và một CPU thread. Kết quả chứa thời gian cho tiền xử lý và lượt forward riêng.

## Lưu trữ và vòng đời

Mỗi dự đoán thành công thêm một hàng SQLite trong một giao dịch. ID, UTC timestamp, xác suất, nguồn và thời gian đủ để tra cứu. Pixel gốc chỉ đi qua bộ nhớ. API feature map không tạo sự kiện lịch sử. Web nạp model khi bắt đầu lifespan. Khi đổi checkpoint, khởi động lại Uvicorn; hệ thống dùng run ID và best epoch để ghép kết quả đánh giá với checkpoint.

Trình duyệt gọi API cùng origin. Swagger UI 5.30.3 được phục vụ từ `frontend/static/swagger`, kèm thông báo bản quyền và giấy phép Apache 2.0 của gói phân phối. Máy chủ mặc định chỉ lắng nghe tại loopback cho demo một máy.
