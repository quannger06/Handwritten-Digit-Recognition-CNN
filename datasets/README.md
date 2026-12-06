# Dữ liệu

Kho có đủ bốn tệp MNIST gốc dạng gzip và bốn tệp IDX đã giải nén trong `MNIST/raw/`. Nguồn dữ liệu là MNIST của Yann LeCun, Corinna Cortes và Christopher J. C. Burges. Các tệp giữ nguyên nội dung phân phối. [Thông tin bộ dữ liệu](https://huggingface.co/datasets/ylecun/mnist) · [Bản phân phối IDX của CVDF](https://github.com/cvdfoundation/mnist).

Chạy `python -m scripts.download_dataset` tại gốc dự án để đọc và kiểm tra kích thước, số mẫu và nhãn. Torchvision dùng lại tệp IDX sẵn có và có thể tải lại dữ liệu còn thiếu.

Dùng `custom/<nhãn 0–9>/` cho ảnh PNG/JPEG một chữ số do nhóm tự chụp hoặc viết bằng tay. Gán nhãn trước khi xem dự đoán. Ghi riêng số ảnh, độ chính xác và lỗi theo người viết hoặc điều kiện chụp. Không có ảnh sinh viên nào được cung cấp trong lần chạy này. [Hướng dẫn dữ liệu](../docs/DATASET_DOCUMENTATION.md).
