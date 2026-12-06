# Giải thích CNN để bảo vệ đồ án

## Từ ANN đến CNN

Một **artificial neural network** kết hợp các phép nhân trọng số, cộng bias và hàm kích hoạt. Với một nơ-ron, đầu ra có dạng `a = f(w·x + b)`. Trong **deep learning**, nhiều lớp nối tiếp học các biểu diễn trung gian từ ví dụ có nhãn. **Convolutional neural network** khai thác cấu trúc không gian của ảnh bằng cách dùng chung một bộ trọng số tại nhiều vị trí. Điều này giúp một filter nhận ra nét có hướng ở những chỗ khác nhau trên ảnh.

```text
1×28×28 → Conv16 → ReLU → Pool → 16×14×14
        → Conv32 → ReLU → Pool → 32×7×7
        → Flatten 1568 → Linear64 → ReLU → Dropout → Linear10
```

## Convolution, kernel và feature map

Một kernel 3×3 nhân từng phần tử với cửa sổ 3×3 tương ứng rồi cộng các tích và bias. Ví dụ, kernel một kênh có hệ số giữa bằng 2, tám hệ số khác bằng 0; tại pixel giữa có giá trị 0,4, đầu ra trước bias là 0,8. Khi trượt kernel qua ảnh, các giá trị tạo thành một **feature map**. Kernel trong mô hình thật được học từ dữ liệu. Ở lớp hai, mỗi filter kết hợp cả 16 kênh đầu vào.

**Stride** là số pixel dịch sau mỗi bước. **Padding** thêm biên trước khi tính convolution. Với chiều dài n, kernel k, padding p, stride s và dilation 1, chiều đầu ra là `floor((n + 2p − k) / s) + 1`. Với n=28, k=3, p=1, s=1 kết quả vẫn là 28.

**ReLU** tính `max(0, x)`, tạo phi tuyến. **Max pooling** giữ kích hoạt lớn nhất trong từng cửa sổ. Cửa sổ 2×2 chứa 1, 3, 2, 0 cho kết quả 3. Stride 2 giảm mỗi chiều không gian còn một nửa. Trang Model Architecture cho xem feature map sau ReLU của hai khối trên ảnh người dùng chọn.

## Classifier và số tham số

| Thành phần | Phép tính tham số (kể cả bias) | Giá trị |
|---|---|---:|
| Conv1 | (1×3×3+1)×16 | 160 |
| Conv2 | (16×3×3+1)×32 | 4.640 |
| Linear1 | (1.568+1)×64 | 100.416 |
| Linear2 | (64+1)×10 | 650 |
| **Tổng** | Đối chiếu bằng `count_parameters` | **105.866** |

**Flatten** thay đổi cách sắp xếp kích thước tensor để mỗi ảnh có 1.568 đặc trưng. **Fully connected layer** học hệ số cho từng kết nối từ mỗi đầu vào tới mỗi đầu ra. Lớp cuối cho mười **logit** — điểm chưa chuẩn hóa. **Softmax** tính `exp(z_i) / sum(exp(z_j))`. Ví dụ hai logit bằng nhau cho hai điểm 0,5; trường hợp thực tế có mười lớp. Hiệu chuẩn xác suất đòi hỏi kiểm chứng riêng.

## Cách mạng học

**Forward propagation** đi từ pixel tới logits. **Loss function** là cross-entropy, tương đương `−log(p_y)` cho nhãn đúng y. Ví dụ điểm của nhãn đúng 0,8 cho loss khoảng 0,223. PyTorch nhận trực tiếp logit và tính log-softmax bên trong CrossEntropyLoss. **Backpropagation** dùng quy tắc dây chuyền để tính đạo hàm của loss theo từng trọng số. **Gradient descent** cập nhật theo hướng giảm loss; Adam dùng ước lượng trung bình của gradient và bình phương gradient. Mỗi mini-batch có một bước cập nhật.

**Underfitting** thường biểu hiện khi mô hình học chưa đủ và cả train/validation còn sai nhiều. **Overfitting** có thể xuất hiện khi train tiếp tục cải thiện trong khi validation đi xuống. Theo dõi cả hai đường qua nhiều epoch. **Dropout** ở đây che ngẫu nhiên 25% kích hoạt của tầng 64 khi train và PyTorch điều chỉnh tỷ lệ các giá trị còn lại. Ở chế độ eval tất cả kích hoạt đi qua. Cấu hình augmented còn thay đổi nhẹ vị trí, tỷ lệ và góc xoay của ảnh train.

## Câu hỏi tự kiểm tra

1. Vì sao 32×7×7 thành 1.568 và lớp Linear đầu chiếm nhiều tham số nhất?
2. Nếu dùng softmax trước CrossEntropyLoss, đầu vào của hàm loss đã thay đổi như thế nào?
3. Vì sao cần cả validation, test và bộ ảnh tự thu thập? Liên hệ từng tập với một quyết định trong quy trình.
4. Khi nhìn feature map sáng ở một nét, có thể nói kênh đó phản ứng mạnh tại vị trí đó. Để kết luận ý nghĩa của filter, cần kiểm tra thêm nhiều ảnh.
