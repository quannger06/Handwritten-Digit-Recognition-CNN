# Bộ dữ liệu và tiền xử lý

Torchvision quản lý bốn tệp ảnh/nhãn MNIST và bản giải nén trong `datasets/MNIST/raw`. Mỗi ảnh là uint8 28×28 grayscale, nhãn nguyên 0–9. Ảnh gốc có nét sáng trên nền tối. [Tài liệu MNIST của Torchvision](https://docs.pytorch.org/vision/main/generated/torchvision.datasets.MNIST.html).

| Nguồn | Vai trò | Số mẫu thực tế | Biến đổi |
|---|---|---:|---|
| Train chính thức | Train | 54.000 | Chuẩn hóa; có thể biến đổi hình học |
| Train chính thức | Validation | 6.000 | Chuẩn hóa |
| Test chính thức | Đánh giá cuối | 10.000 | Chuẩn hóa |

Seed 42 tạo hoán vị chỉ số của 60.000 mẫu. 6.000 chỉ số đầu làm validation, phần còn lại làm train. Hai cấu hình dùng cùng chỉ số; không có chỉ số chung giữa hai fold. Test dùng tệp nguồn độc lập. Việc kiểm tra này bảo đảm cách chia theo bản ghi; nó không phải một phép đối sánh mọi cặp ảnh giữa các tệp gốc.

Quy chuẩn tensor là `(uint8 / 255 − 0.1307) / 0.3081` và shape mỗi mẫu là 1×28×28. Cấu hình augmented lấy góc trong ±10°, hệ số lấy mẫu 0,92–1,08 và dịch tới khoảng 1,7 pixel/chiều trên lưới 28×28. Nội suy song tuyến tính, vùng ngoài ảnh bằng 0 trước chuẩn hóa. Hướng viết được giữ nguyên.

Với ảnh gửi lên website, pipeline đọc nội dung PNG/JPEG, ghép alpha, chuyển grayscale, ước tính nền từ trung vị các pixel biên và lấy nét tương phản. Sau khi loại điểm yếu dưới ngưỡng, crop theo hộp bao, đổi kích thước giữ tỷ lệ sao cho cạnh dài 20 pixel rồi đặt lên nền đen 28×28. Tâm khối lượng của nét được dịch về gần (13,5; 13,5). Ảnh chụp có bóng hoặc nhiều vật thể có thể làm sai hộp bao.

- [Phân bố nhãn từng tập](../results/figures/class_distribution.png)
- Chạy `python -m scripts.export_sample_images` để xuất lưới mẫu và hình tiền xử lý trên máy.
- Pipeline lưu chỉ số baseline và augmented vào `results/experiments/<candidate>/split_indices.npz` và thống kê từng nhãn vào `results/metrics/dataset_statistics.json`.

Để đánh giá bổ sung, thu chữ số từ nhiều người viết và giữ nhãn trước suy luận. Lưu riêng vào `datasets/custom/<digit>/`, ghi nguồn và điều kiện thu. Mẫu MNIST ở dải minh họa trên website được lấy từ fold train. Các ví dụ này không thuộc bộ ảnh tự thu thập.
