# Hướng dẫn sử dụng DigitVision AI

## Mở bản demo

Từ gốc dự án, chạy `.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000`. Mở [trang Recognition](http://127.0.0.1:8000). Trạng thái **Model Ready** đến từ API sau khi backend đọc được checkpoint. Nút hình mặt trời đổi giao diện sáng/tối và lưu lựa chọn trên trình duyệt.

## Nhận dạng

1. Ở **Draw digit**, viết một chữ số trong vùng chấm. Con trượt **Stroke** chỉnh độ dày cho nét kế tiếp. **Undo** bỏ nét cuối, **Clear Canvas** xóa các nét đang vẽ.
2. Hoặc chọn **Upload Image** rồi chọn hoặc kéo thả một ảnh PNG/JPEG. Xem ảnh trước khi bấm **Recognize Digit**. Bấm **Remove Image** dưới ảnh để xóa lựa chọn và kết quả đang hiển thị. Bạn có thể chọn lại cùng tệp. Ứng dụng nhận ảnh đến 12 megapixel, không đặt giới hạn dung lượng tệp.
3. Đọc **Predicted digit**, **Confidence** và **Inference time**. Biểu đồ liệt kê đủ lớp 0–9. Nên xem lại hình đầu vào nếu confidence dưới 75%; ngưỡng này là gợi ý giao diện.
4. Xem bốn ảnh từ original, grayscale, cropped đến final 28×28. Nếu final chứa bóng, viền giấy hoặc nhiều nét ngoài ý muốn, hãy crop sát hơn và chụp lại với nền đều.

**Model Architecture** hiển thị cấu hình từng lớp. Ở mục Feature maps, chọn một ảnh để xem các đáp ứng sau hai lớp ReLU đầu tiên. **Statistics** hiển thị kết quả test và hình thực nghiệm khi có dữ liệu đánh giá phù hợp. **History** cho tìm theo ID, ngày UTC dạng ISO hoặc nguồn canvas/upload, lọc số, đổi thứ tự và chuyển trang. Xóa toàn bộ yêu cầu xác nhận; ảnh gốc không được lưu trong cơ sở dữ liệu.

## Khi gặp lỗi

| Hiển thị | Nguyên nhân thường gặp | Cách xử lý |
|---|---|---|
| Model Not Available | Thiếu hoặc lỗi checkpoint | Chạy pipeline ở gốc dự án rồi khởi động lại Uvicorn |
| Not evaluated yet | Thiếu kết quả tương ứng checkpoint | Chạy `python -m src.evaluate` sau khi đã chọn model |
| No digit found | Ảnh trống hoặc nét quá nhạt | Vẽ lại một chữ số tương phản với nền |
| 413 | Ảnh vượt 12 megapixel | Crop ảnh hoặc giảm độ phân giải rồi xuất lại PNG/JPEG |
| 415 / 422 | Sai định dạng hoặc ảnh lỗi | Kiểm tra nội dung thật của file, xuất lại từ ứng dụng ảnh |

Có thể chạy từ terminal bằng `python -m src.predict "duong-dan/so-viet-tay.png"`. CLI trả JSON và không lưu lịch sử web. Phạm vi demo là một chữ số cô lập trên mỗi ảnh. Accuracy đo trên MNIST không dùng để suy ra độ chính xác cho ảnh chụp điện thoại.
