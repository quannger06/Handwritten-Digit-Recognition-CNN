# Huấn luyện, tiếp tục và tái tạo kết quả

Mở PowerShell tại gốc dự án với môi trường đã cài theo README. Đầu tiên chạy `python -m scripts.check_environment`; xác nhận Python, Torch, CUDA, RAM và dung lượng. CPU được hỗ trợ qua `--device cpu`. Trước khi huấn luyện lại để so sánh với bản bàn giao, sao lưu `models/` và `results/` nếu muốn giữ nguyên các artifact hiện tại.

## Quy trình tái tạo thí nghiệm

```powershell
python -m scripts.run_pipeline --epochs 10 --batch-size 64 --device auto
```

Pipeline chuẩn bị dữ liệu, xuất hình, chạy smoke test, huấn luyện baseline và augmented, so sánh validation, công bố ứng viên được chọn rồi đánh giá test. Cấu hình mặc định là Adam, learning rate 0,001, batch 64, dropout 0,25, seed 42, 10 epoch, patience 4. Loss và accuracy dùng trung bình theo số mẫu, kể cả batch cuối không đủ 64 ảnh.

Augmentation chạy theo batch trên thiết bị huấn luyện. Cấu hình cơ sở dùng dữ liệu gốc. Mỗi ứng viên chỉ cập nhật best khi validation accuracy tăng nghiêm ngặt; nếu bằng nhau giữ epoch đầu. Nếu accuracy hai ứng viên bằng nhau, pipeline giữ baseline theo thứ tự đã định. Tập test được đưa vào evaluator sau bước lựa chọn.

## Chạy từng bước và tiếp tục từ một epoch

```powershell
python -m scripts.download_dataset
python -m scripts.export_sample_images
python -m scripts.smoke_test
python -m src.train --epochs 10 --batch-size 64 --device auto --candidate
python -m src.train --epochs 10 --batch-size 64 --device auto --augment --candidate
python -m scripts.run_pipeline --skip-data --skip-training
```

`--candidate` giữ file trong `results/experiments/baseline/` hoặc `augmented/`. Khi bỏ cờ này, `src.train` cũng công bố ứng viên ra `models/`. Dùng `--skip-data` để tái sử dụng dữ liệu và hình đã có, `--skip-training` để chọn từ các ứng viên đã có và `--skip-evaluation` để chỉ công bố model. `--baseline-only` chạy một ứng viên. Đánh giá riêng bằng `python -m src.evaluate`.

Nếu lần chạy augmented bị gián đoạn sau một epoch đã lưu, lệnh sau nạp last checkpoint, Adam, RNG của CPU/GPU và generator xáo trộn. `--epochs` là tổng số epoch mong muốn, giữ nguyên các tùy chọn khởi tạo của lần chạy.

```powershell
python -m src.train --resume --augment --candidate --epochs 10 --batch-size 64 --device auto
```

Tham số khác gồm `--seed`, `--patience`, `--learning-rate` và `--dropout`. Nếu đổi seed chia tập, dùng cùng `--seed` cho scripts.download_dataset và scripts.export_sample_images. Chỉ dùng checkpoint do dự án tạo và đã biết nguồn gốc. Các file `best_model.pth` và `last_model.pth` chứa cả Adam và cấu hình, do đó lớn hơn tổng byte của các tensor trọng số.

## Đọc kết quả

- Đọc `training_history.csv` để theo dõi loss/accuracy theo epoch và `experiment_summary.csv` để kiểm tra lý do lựa chọn.
- Đọc `evaluation_results.json`, `classification_report.csv`, `misclassifications.csv` và `results/figures/` để phân tích test. Sau khi công bố model mới hãy khởi động lại website.
- Để kiểm tra bộ phần mềm và thiết bị, chạy `python -m scripts.check_environment`. Thời gian và làm tròn số thực có thể thay đổi theo thiết bị, driver và phiên bản thư viện. Khi thay cấu hình, cập nhật số liệu báo cáo từ lần chạy mới.
