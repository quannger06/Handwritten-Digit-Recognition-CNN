# Dữ liệu

Chạy `python -m scripts.download_dataset` tại gốc dự án. Torchvision tải các tệp MNIST nén, kiểm tra checksum của gói khi tải, rồi giải nén vào `MNIST/raw/`. Script đọc lại ảnh và nhãn để kiểm tra kích thước, số lượng và tập nhãn. Chạy lại sẽ dùng các tệp IDX đang có. Dữ liệu và checkpoint lớn được loại khỏi Git.

Dùng `custom/<nhãn 0–9>/` cho ảnh PNG/JPEG một chữ số do nhóm tự chụp hoặc viết bằng tay. Gán nhãn trước khi xem dự đoán. Ghi riêng số ảnh, độ chính xác và lỗi theo người viết hoặc điều kiện chụp. Không có ảnh sinh viên nào được cung cấp trong lần chạy này. [Hướng dẫn dữ liệu](../docs/DATASET_DOCUMENTATION.md).
