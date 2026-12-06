# DigitVision AI

Để tiếp nhận đồ án hoặc viết báo cáo cuối kỳ, bắt đầu từ [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md). Tệp này dẫn tới mã nguồn, dữ liệu, checkpoint, bảng số liệu và từng biểu đồ. Nhóm cũng có thể tải [gói tư liệu viết báo cáo](viết%20báo%20cáo.zip).

**Nhận dạng một chữ số viết tay ngay trong trình duyệt.** Mở demo, viết số từ 0 đến 9 hoặc tải ảnh PNG/JPEG rồi chọn **Recognize Digit** để xem dự đoán, ảnh đầu vào 28 × 28 và điểm của cả mười lớp. [Mở demo trực tuyến](https://quannger06.github.io/Handwritten-Digit-Recognition-CNN/)

Đây là đồ án *Handwritten Digit Recognition Using CNN* cho nhóm ba sinh viên. Mạng PyTorch được huấn luyện từ đầu trên MNIST. Checkpoint được chọn ở epoch 8 theo validation accuracy, nhận đúng **9.923/10.000** ảnh test với **105.866** tham số. [Dashboard thực nghiệm](https://quannger06.github.io/Handwritten-Digit-Recognition-CNN/statistics.html) · [Ma trận nhầm lẫn](results/figures/confusion_matrix.png)

| Chỉ số trên tập test MNIST | Kết quả |
|---|---:|
| Accuracy | 99,23% |
| Macro F1 | 99,22% |
| Cross-entropy loss | 0,02377 |
| Suy luận CPU, một ảnh đã chuẩn hóa trên máy đo | 0,270 ms |

### Bản trực tuyến và bản Python

| | Demo trên GitHub Pages | Ứng dụng FastAPI |
|---|---|---|
| Suy luận | JavaScript dùng trọng số float32 xuất từ checkpoint PyTorch | PyTorch trên CPU |
| Ảnh nhập và lịch sử | Xử lý trong trình duyệt; lưu metadata bằng IndexedDB trên thiết bị | Gửi ảnh tới máy chủ cục bộ; lưu metadata bằng SQLite |
| Giao diện | Canvas, upload, bốn ảnh tiền xử lý, feature maps, thống kê và lịch sử | Cùng giao diện, kèm REST API và Swagger UI |

Điểm test và độ trễ trong bảng được đo bằng Python. Demo hiển thị thời gian suy luận thực tế của thiết bị đang mở trang. Ảnh PNG và JPEG lớn được tự động thu nhỏ theo tỉ lệ trước khi nhận dạng. Demo dùng Canvas còn API dùng libvips và Pillow, nên điểm dự đoán có thể chênh nhẹ giữa hai bản.

## Khởi chạy bản đã huấn luyện

Mở PowerShell tại thư mục chứa `app.py`. Bản clone có sẵn checkpoint đã huấn luyện. Cài môi trường theo hướng dẫn bên dưới, sau đó khởi động ứng dụng. Nếu cần khôi phục một checkpoint suy luận bị thiếu, chạy `python -m scripts.restore_web_checkpoint`.

```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Mở [DigitVision AI](http://127.0.0.1:8000) hoặc [Swagger UI](http://127.0.0.1:8000/docs). Website tải checkpoint một lần khi khởi động. Sau khi cài đặt, các trang, biểu đồ, font hệ thống và Swagger UI đều hoạt động cục bộ. Dừng máy chủ bằng Ctrl+C.

## Chức năng

- **Recognition** cho phép viết bằng chuột, bút hoặc cảm ứng, undo, chỉnh nét, kéo thả PNG/JPEG, xem kết quả, 10 xác suất, thời gian và bốn bước tiền xử lý.
- **Model Architecture** trình bày kích thước, tham số và chức năng của từng lớp. Có thể tải ảnh để xem 16 và 32 feature map thực tế của hai khối tích chập.
- **Statistics** đọc kết quả thực nghiệm, đường học, ma trận nhầm lẫn và các ví dụ sai. **History** tìm kiếm, lọc, sắp xếp, phân trang và xóa sự kiện. **About** mô tả mục tiêu, giới hạn và vai trò.
- Mục tiêu học thuật gồm thiết kế CNN dưới 150.000 tham số, so sánh hai cấu hình bằng validation, và đánh giá mô hình được chọn trên test chính thức.

## Cài đặt trên máy khác

Dùng Python 3.10 hoặc 3.11 và Git. Các lệnh dưới dùng Windows PowerShell. Trên Linux/macOS, kích hoạt bằng `source .venv/bin/activate`.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-dev.txt
python -m scripts.check_environment
```

Nếu PowerShell chặn kích hoạt, thay `python` bằng `.\.venv\Scripts\python.exe` trong từng lệnh. Nếu launcher không thấy Python, dùng đường dẫn đầy đủ tới `python.exe` phiên bản phù hợp để tạo venv. Biến `$env:PYTHONUTF8='1'` giúp terminal Windows hiển thị đường dẫn có dấu.

CPU đủ để chạy demo và huấn luyện. Với GPU NVIDIA, chọn bộ PyTorch tương thích với driver rồi kiểm tra bằng `python -m scripts.check_environment`. [Hướng dẫn cài đặt từng phiên bản của PyTorch](https://pytorch.org/get-started/previous-versions/).

## Dữ liệu, huấn luyện, đánh giá

```powershell
python -m scripts.download_dataset
python -m scripts.export_sample_images
python -m scripts.smoke_test
python -m src.train --epochs 10 --batch-size 64 --device auto
python -m src.evaluate
```

Các lệnh trên chạy cấu hình cơ sở. Để tái tạo đầy đủ phép so sánh đã báo cáo, chạy lệnh sau, gồm cả tải dữ liệu, xuất hình, smoke test, huấn luyện hai cấu hình, chọn checkpoint và đánh giá.

```powershell
python -m scripts.run_pipeline --epochs 10 --batch-size 64 --device auto
```

Các lần huấn luyện mới ghi kết quả vào thư mục thí nghiệm tương ứng. Hướng dẫn giữ bản chạy cũ, tiếp tục từ checkpoint và dùng CPU có trong [hướng dẫn huấn luyện](docs/TRAINING_GUIDE.md).

## Kiểm thử

```powershell
python -m pytest -v
python -m ruff check .
```

Pytest dùng thư mục tạm và model fixture cho unit test. Một kiểm thử tích hợp đọc MNIST nếu đã tải. Dữ liệu giả lập trong test chỉ dùng để kiểm tra hợp đồng phần mềm.

Để đối chiếu bản web với PyTorch, chạy `python -m scripts.check_browser_model` sau khi cài Node.js, tải MNIST và checkpoint. Trên 100 tensor đầu vào chung (10 ảnh mỗi chữ số), hai bản chọn cùng lớp ở cả 100 ảnh. Sai khác xác suất lớn nhất là 0,00000045.

## Dựng lại demo GitHub Pages

Bản demo dùng lại HTML, CSS và JavaScript của ứng dụng Python. Thư mục `models/browser/` chứa trọng số suy luận và checksum SHA-256. Có thể dựng lại từ bản clone với Jinja2 và Python mà chưa cần cài PyTorch.

```powershell
python -m pip install jinja2
python -m scripts.build_pages
python -m http.server 8080 --bind 127.0.0.1 --directory .cache/pages
```

Mở [bản xem thử](http://127.0.0.1:8080). Khi chọn checkpoint mới, chạy `python -m src.evaluate`, `python -m scripts.export_web_model` rồi dựng lại. GitHub Pages phục vụ nội dung đã dựng từ thư mục gốc của nhánh `gh-pages`; nhánh `main` chứa mã nguồn và kết quả nghiên cứu.

## Cấu trúc và công nghệ

| Thư mục | Thành phần |
|---|---|
| `src/`, `scripts/` | PyTorch, Torchvision, NumPy, libvips, Pillow, huấn luyện, suy luận, pipeline |
| `datasets/` | MNIST dạng IDX và thư mục ảnh tự thu thập |
| `models/` | Checkpoint tốt nhất, checkpoint cuối và metadata của cấu hình được chọn |
| `results/experiments/` | Hai thí nghiệm riêng, chỉ số chia tập, checkpoint và lịch sử |
| `results/metrics/`, `results/figures/`, `results/logs/` | CSV, JSON, log, biểu đồ dùng pandas, scikit-learn, Matplotlib và Seaborn |
| `backend/`, `database/` | FastAPI, Pydantic, SQLite, cơ sở dữ liệu tự khởi tạo |
| `frontend/`, `app.py` | Jinja2, HTML Canvas, CSS, JavaScript và điểm vào của Uvicorn |
| `tests/`, `docs/` | Pytest, tài liệu sử dụng, thiết kế và báo cáo |

## Phân công và phạm vi

Thành viên 1 phụ trách mô hình và huấn luyện, thành viên 2 phụ trách dữ liệu và đánh giá, thành viên 3 phụ trách website và tích hợp. Các nhiệm vụ, file bàn giao và câu hỏi bảo vệ nằm trong [bảng phân công](docs/TEAM_ASSIGNMENT.md).

Ứng dụng phân loại **một chữ số** và chỉ lưu metadata dự đoán vào SQLite. Kết quả test áp dụng cho MNIST. Nhóm có thể đo thêm trên nét chữ tự thu thập, kiểm tra độ hiệu chuẩn confidence và nghiên cứu tách số trên ảnh nền phức tạp. [Giới hạn và thiết kế](docs/PROJECT_OVERVIEW.md).

## Tài liệu và tham khảo

- [Hướng dẫn demo](docs/USER_GUIDE.md) · [API](docs/API_DOCUMENTATION.md) · [Kiến trúc](docs/SYSTEM_ARCHITECTURE.md)
- [Lý thuyết CNN](docs/CNN_EXPLANATION.md) · [Chuẩn bị dữ liệu](docs/DATASET_DOCUMENTATION.md) · [Kết quả và hình minh họa](https://quannger06.github.io/Handwritten-Digit-Recognition-CNN/statistics.html)
- [Torchvision MNIST](https://docs.pytorch.org/vision/main/generated/torchvision.datasets.MNIST.html) · [PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)
