# Phân công kỹ thuật cho nhóm ba sinh viên

Đây là kế hoạch để nhóm tiếp quản, phát triển và bảo vệ sản phẩm. Nhóm điền tên thật sau khi thống nhất nhiệm vụ.

| Vai trò | File và phạm vi chính | Sản phẩm bàn giao | Minh chứng khi bảo vệ |
|---|---|---|---|
| Thành viên 1 · AI Model Development and Training | `src/config.py`, `model.py`, `train.py`, `predict.py`, `models/`, test model/prediction/training, CNN_EXPLANATION và TRAINING_GUIDE | Kiến trúc, checkpoint tốt nhất và cuối, lịch sử loss/accuracy, quy trình resume | Tính 105.866 tham số, giải thích logits, dropout, Adam và chọn epoch bằng validation |
| Thành viên 2 · Dataset Processing and Model Evaluation | `datasets/`, scripts download/export, `src/dataset.py`, `preprocessing.py`, `evaluate.py`, `visualization.py`, `results/`, test dữ liệu/xử lý ảnh, DATASET_DOCUMENTATION và EXPERIMENT_REPORT | Chỉ số chia tập, bộ tiền xử lý, phân bố nhãn, CSV per-class, confusion matrix và danh sách lỗi | Tái tạo fold, so sánh macro/weighted F1, đọc một ô nhầm lẫn và truy ngược tới ảnh gốc |
| Thành viên 3 · Web Application and System Integration | `frontend/`, `backend/`, `database/`, `app.py`, test API/SQLite/feature maps, API_DOCUMENTATION và USER_GUIDE | Demo canvas/upload, feature maps, API schema, lưu lịch sử và kiểm thử trạng thái lỗi | Mô tả một POST từ browser đến SQLite; trình diễn tệp hỏng, mô hình thiếu và xóa có xác nhận |

## Bàn giao giữa các phần

1. Thành viên 1 và 2 thống nhất tensor float32 kích thước N×1×28×28, mean/std, thứ tự lớp, cấu hình seed và giao thức chọn checkpoint.
2. Thành viên 1 và 3 giữ hợp đồng đầu ra gồm mười xác suất, lớp argmax, confidence và thời gian. Cùng kiểm tra việc tắt dropout khi suy luận.
3. Thành viên 2 và 3 đối chiếu dashboard với JSON/CSV và ảnh trong figures. Cả nhóm chạy Pytest, Ruff, kiểm tra một ảnh PNG và một nét vẽ tay.
4. Cả nhóm cùng viết báo cáo, thiết kế slide, tập diễn giải confusion matrix, phân tích lỗi và trình diễn trực tiếp. Mỗi người chuẩn bị một thao tác demo gắn với phần mình phụ trách.

## Git

Dự án dùng repository cục bộ, nhánh chính `main`. Có thể tích hợp trên `develop` và dùng `feature/ai-model`, `feature/dataset-evaluation`, `feature/web-application` cho ba mảng. Mỗi người tự commit thay đổi thật. Dữ liệu, môi trường, SQLite và trọng số được loại khỏi Git. Nếu chuyển máy bằng Git, dựng và chạy lại pipeline hoặc chuyển checkpoint đáng tin cậy của nhóm qua kênh riêng.
