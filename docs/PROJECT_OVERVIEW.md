# Tổng quan đồ án

**Câu hỏi nghiên cứu.** Một CNN dưới 150.000 tham số có thể phân loại chữ số MNIST với accuracy đạt mục tiêu 98% và chạy suy luận trên CPU nhanh đến mức nào?

**Đối tượng.** Mỗi mẫu có một nhãn duy nhất trong 0–9. Chương trình học có giám sát từ ảnh và nhãn MNIST. Sau khi huấn luyện, một ứng dụng cục bộ nhận ảnh mới, hiển thị các bước biến đổi và giải thích đầu ra bằng xác suất từng lớp.

**Thiết kế kiểm chứng.** Cố định seed và chỉ số train/validation, huấn luyện cùng kiến trúc trong hai điều kiện. Chọn epoch và cấu hình bằng validation accuracy. Giữ riêng 10.000 ảnh test để đo accuracy, cross-entropy, macro/weighted F1 và lỗi theo từng lớp. [Dashboard thực nghiệm](https://quannger06.github.io/Handwritten-Digit-Recognition-CNN/statistics.html).

**Phạm vi sử dụng.** Viết một số tương phản rõ, tránh viền giấy và nhiều ký tự. CNN luôn có mười đầu ra nên một ảnh ngoài phân phối vẫn có thể được gán nhãn với confidence cao. API từ chối ảnh trống, ảnh quá lớn và dữ liệu hỏng. Hệ thống chạy trên máy trình diễn, hỗ trợ CPU và GPU CUDA tùy chọn trong huấn luyện.

**Bàn giao.** Mã huấn luyện, checkpoint, dữ liệu gốc, tập chỉ số phân chia, kết quả đo, website năm trang và tài liệu bảo vệ đều nằm trong dự án. Các vai trò nhóm là kế hoạch phân công. [Phân công và nghiệm thu](TEAM_ASSIGNMENT.md).
