# DigitVision AI — hồ sơ bàn giao dự án

**Cập nhật ngày 07/12/2026.** Đây là điểm bắt đầu cho thành viên nhóm, ChatGPT và GPT Work khi viết báo cáo cuối kỳ về *Handwritten Digit Recognition Using CNN*. Dùng nhánh `main` để đọc mã và số liệu. Khi viết phần thực nghiệm, dẫn tới bảng hoặc hình đã tạo từ lần chạy được chọn. Phần việc của từng thành viên cần được nhóm xác nhận trước khi điền tên.

| Cần làm gì? | Mở tài liệu nào? |
|---|---|
| Viết phương pháp và kết quả | [Báo cáo thực nghiệm](docs/EXPERIMENT_REPORT.md) · [So sánh hai cấu hình](results/metrics/experiment_summary.csv) · [Kết quả test gốc](results/metrics/evaluation_results.json) |
| Phân tích một lỗi cụ thể | [77 ảnh bị đoán sai, theo chỉ số MNIST](results/metrics/misclassifications.csv) · [Hình lỗi](results/figures/misclassified_samples.png) · [Ma trận nhầm lẫn](results/figures/confusion_matrix.png) |
| Tìm hình, đề cương và phân công | [Thư mục viết báo cáo](viết%20báo%20cáo/) · [Bản ZIP dùng ngoại tuyến](viết%20báo%20cáo.zip) · [Phân công gợi ý](docs/TEAM_ASSIGNMENT.md) |
| Chạy hoặc trình diễn | [README và cách cài đặt](README.md) · [Demo GitHub Pages](https://quannger06.github.io/Handwritten-Digit-Recognition-CNN/) · [Trang thống kê](https://quannger06.github.io/Handwritten-Digit-Recognition-CNN/statistics.html) |

## 1. Mục tiêu và yêu cầu

Đồ án của nhóm ba sinh viên giải bài toán phân loại **một chữ số viết tay 0–9 trên mỗi ảnh**. Mục tiêu thực nghiệm là huấn luyện CNN từ đầu, có dưới 150.000 tham số học được và đạt ít nhất 98% accuracy trên tập test chính thức của MNIST. Nhóm cần giải thích từng lớp, so sánh hai cấu hình cùng điều kiện chia tập và báo cáo cả các trường hợp dự đoán sai. [Tổng quan đề tài](docs/PROJECT_OVERVIEW.md)

Giao diện tiếng Anh có năm trang gồm nhận dạng, kiến trúc, thống kê, lịch sử và giới thiệu. Người dùng có thể vẽ bằng chuột/cảm ứng, hoàn tác, xóa nét, chọn hoặc kéo thả PNG/JPEG, xóa ảnh đã chọn và xem kết quả tiền xử lý. Một lượt nhận dạng hiển thị chữ số, mười xác suất và thời gian suy luận. Trang kiến trúc cho xem feature map của ảnh người dùng chọn. [Hướng dẫn demo](docs/USER_GUIDE.md)

## 2. Kiến trúc hệ thống

| Thành phần | Đường đi của dữ liệu | Nơi lưu |
|---|---|---|
| Huấn luyện và đánh giá | Torchvision đọc MNIST → chia tập cố định → PyTorch huấn luyện hai ứng viên → chọn checkpoint bằng validation → đánh giá một lần chạy trên test | Checkpoint trong `models/`, bằng chứng trong `results/` |
| Web công khai, nhánh `gh-pages` | HTML/CSS/JS → Canvas xử lý ảnh → JavaScript chạy CNN với trọng số float32 xuất từ PyTorch → hiển thị kết quả | Ảnh xử lý trên thiết bị. IndexedDB lưu lịch sử của trình duyệt |
| Ứng dụng cục bộ | Uvicorn → FastAPI/Jinja2 → libvips, Pillow và NumPy chuẩn bị ảnh → PyTorch suy luận trên CPU → JSON và ảnh xem trước | SQLite lưu metadata từng lượt, gồm nhãn dự đoán, confidence, mười xác suất, nguồn, thời gian suy luận và mốc UTC |

PyTorch và JavaScript dùng cùng trọng số. Hai bên cùng trả về `prediction`, `confidence`, `probabilities`, `inference_time_ms`, `preprocessing_time_ms`, `low_confidence` và bốn ảnh trung gian. Hai cách nội suy ảnh gốc có thể cho kết quả hơi khác nhau. Trang Pages tải các tệp tĩnh, còn các endpoint HTTP thực nằm ở bản FastAPI. [Luồng hệ thống](docs/SYSTEM_ARCHITECTURE.md) · [Hợp đồng API](docs/API_DOCUMENTATION.md)

## 3. Bộ dữ liệu và tiền xử lý

| Tập | Số ảnh | Vai trò |
|---|---:|---|
| Train | 54.000 | Cập nhật trọng số |
| Validation | 6.000 | Chọn epoch và ứng viên |
| Test chính thức | 10.000 | Đo kết quả cuối và phân tích lỗi |

Train và validation lấy từ cùng hoán vị ngẫu nhiên của 60.000 chỉ số train chính thức, seed 42. Hai ứng viên dùng cùng các chỉ số. Mỗi ảnh MNIST là grayscale uint8 kích thước 28 × 28. Phép chuẩn hóa là `(pixel/255 − 0,1307) / 0,3081`. Tensor cho mô hình có dạng `N × 1 × 28 × 28`. Kho có bốn tệp ảnh/nhãn IDX và bốn bản gzip tương ứng. [Nguồn dữ liệu](datasets/README.md) · [Phân bố nhãn](results/metrics/dataset_statistics.json)

Với ảnh tải lên, hệ thống thu nhỏ theo tỉ lệ tới cạnh làm việc tối đa 1.024 px, xử lý độ trong suốt và nền sáng/tối, tìm hộp bao nét, đưa cạnh dài của nét về 20 px rồi căn tâm khối lượng trên nền 28 × 28. Bốn ảnh xem trước lần lượt là ảnh làm việc, grayscale, vùng cắt và đầu vào cuối. Ảnh trống hoặc tệp hỏng nhận phản hồi lỗi. [Mã Python](src/preprocessing.py) · [Mã trình duyệt](frontend/pages/image.js) · [Hình minh họa](results/figures/preprocessing_comparison.png)

## 4. Kiến trúc mô hình

| Bước theo thứ tự | Kích thước đầu ra mỗi ảnh | Tham số học được |
|---|---|---:|
| Conv 3 × 3, 1 → 16 kênh, padding 1, ReLU | 16 × 28 × 28 | 160 |
| MaxPool 2 × 2 | 16 × 14 × 14 | 0 |
| Conv 3 × 3, 16 → 32 kênh, padding 1, ReLU | 32 × 14 × 14 | 4.640 |
| MaxPool 2 × 2, Flatten | 32 × 7 × 7 → 1.568 | 0 |
| Linear 1.568 → 64, ReLU, Dropout 0,25 | 64 | 100.416 |
| Linear 64 → 10 | 10 logits | 650 |
| **Tổng** | **10 lớp** | **105.866** |

`CrossEntropyLoss` nhận logits khi huấn luyện. Khi suy luận, ứng dụng tắt dropout, áp dụng softmax và trả lớp có điểm lớn nhất. Cảnh báo confidence dưới 0,75 là gợi ý giao diện. Mười xác suất chưa được hiệu chuẩn trên bộ ảnh thực tế độc lập. [Định nghĩa DigitCNN](src/model.py) · [Kích thước từng lớp do PyTorch ghi](models/model_info.json)

## 5. Cấu hình và kết quả huấn luyện

Cả hai ứng viên dùng Adam, learning rate 0,001, batch size 64, tối đa 10 epoch, patience 4 và seed 42. Cả hai đã chạy đủ 10 epoch. Baseline dùng ảnh gốc. Augmented thêm biến đổi hình học ngẫu nhiên trên train: xoay đến ±10°, hệ số tỉ lệ 0,92–1,08 và dịch đến khoảng 1,7 px mỗi chiều. Việc chọn epoch dùng validation accuracy cao nhất, giữ lần đạt đầu tiên khi bằng điểm. [Cấu hình](src/config.py) · [Triển khai huấn luyện](src/train.py) · [Quy trình chọn ứng viên](scripts/run_pipeline.py)

| Ứng viên | Epoch được chọn | Validation accuracy | Validation loss tại epoch đó | Tổng thời gian các epoch |
|---|---:|---:|---:|---:|
| Baseline | 9 | 98,9833% | 0,04327 | 26,89 s |
| Augmented | 8 | 99,2333% | 0,03299 | 34,34 s |

Augmented nhận đúng thêm 15 trong 6.000 ảnh validation, chênh 0,25 điểm phần trăm. Checkpoint được chọn là **augmented, epoch 8**. Lần huấn luyện này dùng một seed. [Bảng so sánh](results/metrics/experiment_summary.csv) · [Lịch sử theo epoch](results/metrics/training_history.csv)

| Chỉ số cuối trên MNIST test | Giá trị |
|---|---:|
| Đúng / tổng · sai | 9.923 / 10.000 · 77 |
| Accuracy | 99,23% |
| Macro precision / recall / F1 | 99,2183% / 99,2265% / 99,2210% |
| Weighted F1 | 99,2297% |
| Cross-entropy loss | 0,023773 |
| Thời gian forward trung bình trên CPU | 0,2703 ms/ảnh |

Macro F1 là trung bình F1 của mười lớp với trọng số bằng nhau. Weighted F1 dùng số mẫu của từng lớp làm trọng số. Hai cặp nhầm nhiều nhất đều có 7 trường hợp: số 7 thành 2 và số 9 thành 4. Recall của số 9 là 98,12%, với 19 lỗi trên 1.009 ảnh. Phép đo tốc độ dùng một luồng CPU, 32 lượt làm nóng, sau đó đo 256 lượt forward trên tensor đã chuẩn hóa. Thời gian này chỉ mô tả bước chạy mạng. [Kết quả gốc](results/metrics/evaluation_results.json) · [Bảng theo lớp](results/metrics/classification_report.csv) · [Mã đo](src/evaluate.py)

## 6. Công nghệ, môi trường và tái tạo

Python 3.10 hoặc 3.11 dùng cho dự án. Lần huấn luyện ghi nhận Python 3.10.11, PyTorch 2.7.1+cu126, Torchvision 0.22.1+cu126, CUDA 12.6 và GPU RTX 4050 Laptop. Phép đo độ trễ dùng CPU Intel Core i5-13450HX. NumPy, Pillow và libvips xử lý ảnh. pandas, scikit-learn, Matplotlib và Seaborn tạo bảng, chỉ số và hình. FastAPI, Uvicorn, Jinja2, SQLite, JavaScript/Canvas và IndexedDB phục vụ hai bản ứng dụng. Pytest và Ruff dùng cho kiểm thử. Node.js dùng khi so sánh hai bản suy luận. [Môi trường thí nghiệm](results/metrics/training_environment.json) · [Phiên bản gói đã kiểm tra khi bàn giao](requirements-tested.txt)

Sau khi cài các phụ thuộc theo [README](README.md), chạy từ thư mục gốc:

| Việc cần làm | Lệnh |
|---|---|
| Chạy ứng dụng với checkpoint trong Git | `python -m uvicorn app:app --host 127.0.0.1 --port 8000` |
| Kiểm tra bộ kiểm thử và quy tắc mã | `python -m pytest -q` rồi `python -m ruff check .` |
| Đối chiếu JavaScript với PyTorch | `python -m scripts.check_browser_model` |
| Dựng bản Pages cục bộ | `python -m scripts.build_pages` rồi `python -m http.server 8080 --bind 127.0.0.1 --directory .cache/pages` |
| Tái lập thí nghiệm hai ứng viên | `python -m scripts.run_pipeline --epochs 10 --batch-size 64 --device auto` |

Chạy lại pipeline sẽ ghi checkpoint và kết quả mới. Dùng một bản clone riêng nếu cần so sánh với lần đã dùng trong báo cáo. [Hướng dẫn huấn luyện và tiếp tục từ checkpoint](docs/TRAINING_GUIDE.md)

## 7. Bản đồ thư mục và chức năng từng tệp

Các tên trong cùng hàng dưới đây là tệp cùng thư mục. Kho lưu cả đầu vào và đầu ra của thí nghiệm. Bản ZIP phục vụ gửi cho nhóm, còn đường dẫn ở gốc repo là nguồn để tra cứu phiên bản hiện tại.

### Mã ứng dụng

| Nơi lưu | Tệp và chức năng |
|---|---|
| Gốc | `app.py` cung cấp đối tượng ASGI cho Uvicorn. `README.md` hướng dẫn sử dụng. `PROJECT_CONTEXT.md` là hồ sơ hiện tại. `AGENTS.md` hướng dẫn duy trì hồ sơ. |
| Gốc · cấu hình | `requirements.txt` khai báo phụ thuộc chạy. `requirements-dev.txt` bổ sung gói kiểm thử. `requirements-tested.txt` ghi phiên bản thực dùng khi bàn giao. `pyproject.toml` cấu hình Ruff và Pytest. `.gitattributes` chỉ định tệp nhị phân. `.gitignore` quy định tệp cục bộ. |
| `src/` | `config.py` chứa đường dẫn và tham số mặc định. `dataset.py` đọc MNIST, chia tập, tạo DataLoader và chuẩn hóa. `model.py` định nghĩa DigitCNN. `train.py` tăng cường dữ liệu, học, lưu và tiếp tục checkpoint. |
| `src/` | `preprocessing.py` giải mã và căn tâm ảnh người dùng. `predict.py` nạp mô hình, dự đoán, tạo feature map và cung cấp CLI. `evaluate.py` tính chỉ số test, lỗi và độ trễ. `visualization.py` vẽ biểu đồ và lưới ảnh. `utils.py` đặt seed, chọn thiết bị và ghi tệp nguyên tử. |
| `backend/` | `api.py` tạo FastAPI, khai báo route, trang và vòng đời ứng dụng. `services.py` quản lý checkpoint, metadata, số liệu và lịch sử học. `schemas.py` định nghĩa kiểu phản hồi. `database.py` quản lý bảng lịch sử SQLite. |
| `frontend/templates/` | `base.html` tạo bố cục chung. `icons.html` chứa biểu tượng. `index.html` là bàn nhận dạng. `architecture.html` hiển thị các lớp và feature map. `statistics.html` hiển thị kết quả. `history.html` tra cứu lịch sử. `about.html` giới thiệu đồ án. |
| `frontend/static/js/` | `app.js` xử lý điều hướng API, trạng thái và giao diện chung. `canvas.js` xử lý vẽ, chọn/xóa ảnh và nhận dạng. `architecture.js` yêu cầu feature map. `statistics.js` dựng biểu đồ và các chỉ số. `history.js` lọc, phân trang và xóa lịch sử. |
| `frontend/static/` | `css/style.css` tạo kiểu chung, `css/responsive.css` điều chỉnh theo màn hình. `images/mnist-strip.png` là dải ảnh mẫu. Thư mục `swagger/` chứa JS, CSS, favicon và các tệp LICENSE/NOTICE của Swagger UI cục bộ. |
| `frontend/pages/` | `image.js` chuẩn bị ảnh bằng Canvas. `model.js` thực hiện forward CNN. `history-store.js` giao tiếp IndexedDB. `runtime.js` tải và xác minh trọng số, nối các thao tác của giao diện với ba thành phần trên. |

### Công cụ, kiểm thử và tài liệu

| Nơi lưu | Tệp và chức năng |
|---|---|
| `scripts/` · dữ liệu | `download_dataset.py` tải/kiểm tra MNIST, ghi thống kê. `export_sample_images.py` xuất lưới mẫu và ảnh minh họa tiền xử lý. `smoke_test.py` kiểm tra nhanh chuỗi tính toán. |
| `scripts/` · thí nghiệm | `run_pipeline.py` chạy và so sánh ứng viên trước khi đánh giá. `check_environment.py` đọc môi trường Python và thiết bị. |
| `scripts/` · web | `export_web_model.py` xuất trọng số và manifest. `restore_web_checkpoint.py` khôi phục checkpoint suy luận khi tệp này thiếu. `check_browser_model.py` so sánh hai bản forward. `build_pages.py` kết xuất năm trang tĩnh và tài nguyên triển khai. |
| `tests/` | `conftest.py` tạo fixture. `test_dataset.py` kiểm tra dữ liệu/chia tập. `test_model.py` kiểm tra mạng. `test_training.py` kiểm tra học và resume. `test_preprocessing.py` kiểm tra ảnh. `test_prediction.py` kiểm tra đầu ra. `test_feature_maps.py` kiểm tra bản đồ kích hoạt. `test_database.py` kiểm tra SQLite. `test_api.py` kiểm tra hợp đồng HTTP và upload. |
| Gói Python | `__init__.py` trong `src/`, `backend/`, `scripts/` và `tests/` đánh dấu các Python package. |
| `docs/` | `PROJECT_OVERVIEW.md` nói về mục tiêu và phạm vi. `CNN_EXPLANATION.md` giải thích mạng. `DATASET_DOCUMENTATION.md` mô tả dữ liệu. `TRAINING_GUIDE.md` chỉ dẫn tái tạo thí nghiệm. `EXPERIMENT_REPORT.md` là báo cáo thực nghiệm bằng tiếng Anh. |
| `docs/` | `SYSTEM_ARCHITECTURE.md` mô tả luồng hệ thống. `API_DOCUMENTATION.md` mô tả endpoint. `USER_GUIDE.md` hướng dẫn demo. `TEAM_ASSIGNMENT.md` là kế hoạch phân công. |

### Dữ liệu, checkpoint và kết quả

| Nơi lưu | Tệp và chức năng |
|---|---|
| `datasets/` | `README.md` ghi nguồn và cách kiểm tra. Trong `MNIST/raw/`, tiền tố `train` và `t10k` chỉ tập train và test, hậu tố `images-idx3-ubyte` và `labels-idx1-ubyte` chỉ ảnh và nhãn. Mỗi tệp có bản `.gz`. `custom/.gitkeep` giữ chỗ cho bộ ảnh nhóm tự thu thập. |
| `models/` | `best_model.pth` là checkpoint được chọn, `last_model.pth` ghi trạng thái epoch cuối, `model_info.json` ghi lớp, cấu hình và mã lần chạy. Trong `browser/`, `weights.f32` chứa các tensor liên tiếp, `manifest.json` mô tả shape/offset và SHA-256, `dashboard.json` chứa chỉ số đã chọn để hiển thị. |
| `results/experiments/{baseline,augmented}/` | Mỗi thư mục có `best_model.pth`, `last_model.pth`, `split_indices.npz` (chỉ số train/validation và seed), `training_history.csv` (số liệu theo epoch), `training.log` (nhật ký học). `results/logs/training.log` là bản nhật ký của ứng viên đã công bố. |
| `results/metrics/` | `dataset_statistics.json` ghi kích thước/phân bố nhãn. `experiment_summary.csv` so sánh hai ứng viên. `training_history.csv` ghi lịch sử ứng viên được chọn. `training_environment.json` ghi môi trường thí nghiệm dùng trong báo cáo. |
| `results/metrics/` | `evaluation_results.json` chứa accuracy, F1, loss, confusion matrix và độ trễ. `classification_report.csv` ghi precision/recall/F1/support từng lớp. `misclassifications.csv` ghi chỉ số ảnh, nhãn thật, nhãn dự đoán và confidence cho từng lỗi. |
| `results/figures/` | `dataset_samples.png` là mẫu train. `class_distribution.png` biểu diễn phân bố lớp. `preprocessing_comparison.png` minh họa chuẩn hóa ảnh. `training_accuracy.png` và `training_loss.png` là đường học. |
| `results/figures/` | `confusion_matrix.png` có hàng là nhãn thật, cột là nhãn dự đoán. `precision_recall_f1.png` là điểm từng lớp. `misclassified_samples.png` là các ví dụ sai. `prediction_samples.png` là các ví dụ dự đoán trên test. |
| `viết báo cáo/` và ZIP cùng tên | Bản bàn giao ngoại tuyến có `BẮT ĐẦU.html` (đề cương và liên kết), `kiem-thu/ket-qua.txt` (biên bản), `minh-hoa/` (ba ảnh desktop/mobile/kết quả), `ma-nguon/` (trích mã theo đường dẫn tương ứng), cùng bản sao README, tài liệu và số liệu của lần bàn giao. |
| Khi chạy trên máy | `database/history.db` do FastAPI tự tạo. `.venv/` là môi trường cài đặt. `.cache/pages/` là đầu ra dựng trang tĩnh. Người tiếp quản có thể tái tạo chúng từ kho. |

## 8. Quyết định kỹ thuật và các lỗi đã khắc phục

| Quyết định hoặc lỗi đã gặp | Cách xử lý và cách kiểm chứng |
|---|---|
| Cần trình diễn qua Internet và vẫn có API để giảng viên thử trên máy | Xuất trọng số PyTorch float32 để GitHub Pages chạy CNN bằng JavaScript. Duy trì FastAPI cho bản cục bộ. Hai bản chọn cùng lớp trên 100/100 tensor chung, chênh xác suất lớn nhất khoảng 4,50 × 10⁻⁷. |
| Trang từng còn chữ 5 MiB và từ chối ảnh trên 12 MP | Bỏ các chặn dung lượng/độ phân giải của ứng dụng, thu nhỏ trước khi nhận dạng. API đã thử ảnh 24 MP. Web công khai đã nhận đúng số 7 với JPEG 48 MP và PNG 16 MP nặng 16.009.241 byte. |
| Sau khi chọn ảnh, người dùng từng không xóa hoặc chọn lại được cùng tệp | Nút Remove Image thu hồi phần xem trước, đặt lại bộ chọn và kết quả. Kiểm tra chọn lại cùng tệp, kéo thả, xóa kết quả và dùng trên màn hình 375 px. |
| Người dùng từng thấy giao diện cũ sau triển khai | Bản dựng gắn mã băm nội dung vào URL JavaScript và CSS. Kiểm tra bản phát hành bằng đường dẫn Pages công khai sau khi cập nhật nhánh `gh-pages`. |
| Tránh hiển thị số liệu của checkpoint khác | Khớp mã lần chạy và epoch giữa metadata với kết quả. Bản web kiểm SHA-256 của trọng số. Khi thiếu checkpoint, API báo trạng thái thiếu model. |

[Biên bản kiểm thử](viết%20báo%20cáo/kiem-thu/ket-qua.txt) · [Tạo bản triển khai](scripts/build_pages.py) · [Nạp checkpoint và kiểm tra kết quả](backend/services.py)

## 9. Trạng thái bàn giao và hướng phát triển

**Đã hoàn thành.** Pipeline MNIST, hai lần huấn luyện, chọn và đánh giá checkpoint, xuất mô hình web, năm trang giao diện, FastAPI, lịch sử, các bản đồ kích hoạt và triển khai GitHub Pages. Lần kiểm tra bàn giao đạt 50/50 bài Pytest và Ruff đạt. Hồ sơ có báo cáo thực nghiệm, chín hình kết quả và ba ảnh giao diện.

**Đang thực hiện.** Nhóm đang dùng kho này để viết báo cáo cuối kỳ. Cần chốt tên, mã sinh viên, đóng góp thực tế, mẫu trình bày của môn học và bản thảo nhóm sẽ nộp. Bảng phân công trong kho là gợi ý cho nhóm.

**Chưa có kết quả đo.** Chưa có bộ chữ số độc lập của sinh viên có nhãn để đánh giá ảnh chụp thực tế. Chưa có thống kê qua nhiều seed, thí nghiệm hiệu chuẩn confidence hoặc phép đánh giá chuỗi nhiều chữ số. Kết quả 99,23% áp dụng cho tập test MNIST đã nêu.

**Hướng phát triển.** Ưu tiên thu ảnh từ người viết mới, ghi nhãn trước khi suy luận, đo riêng theo người và điều kiện chụp. Tiếp theo, chạy nhiều seed để ước lượng độ ổn định của mức tăng 0,25 điểm phần trăm, rồi kiểm tra hiệu chuẩn confidence. Muốn đọc cả dãy số cần thêm bước phát hiện hoặc tách ký tự và một tập đánh giá tương ứng.

## 10. Cách cập nhật hồ sơ

Sau mỗi thay đổi quan trọng về dữ liệu, mô hình, API, giao diện, cách triển khai hoặc tiến độ, người thực hiện cập nhật mục tương ứng và ngày xác minh trong cùng commit. Khi có lần huấn luyện mới, đối chiếu `run_id` và `best_epoch` của checkpoint, metadata và kết quả trước khi sửa bảng. Ghi lại lỗi thực sự đã tái kiểm tra, nguồn số liệu mới và việc còn mở. Dùng đường dẫn tương đối để GPT Work và thành viên có thể đọc từ một bản clone. [Quy ước cho người và AI tiếp quản](AGENTS.md)
