# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603335
Link fork GitHub: https://github.com/Russia-phanng/K5-L2-DAY18-NguyenPhuongNga-2A202603335-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab (T4 GPU)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Kết quả đối chiếu từ lệnh `python scripts/lab.py labels` (so sánh nhãn đã rà với nhãn gán sẵn của YOLO26x):
- Tập `test_real` (24 ảnh): **giữ nguyên 129, chỉnh 0, thêm 1, xóa 14** (tổng 130 box hợp lệ sau khi lọc).
- Tập `real_train` (30 ảnh): **giữ nguyên 141, chỉnh 2, thêm 6, xóa 34** (tổng 149 box hợp lệ sau khi lọc).

Các lỗi gán nhãn chính phát hiện được ở bản sơ bộ gồm: (1) gán nhầm người đang đi xe đạp thành `person` ở tập `test_real` (tổng 6 box bị xóa tại `r011.jpg`, `r012.jpg`, `r025.jpg`, `r031.jpg`, `r033.jpg` do quy tắc chỉ gán người đi bộ/đứng); (2) dự đoán nhầm dải ngang lớn sát mép dưới ảnh (`y` từ ~266–300) thành `car` như ở `r019.jpg`, `r030.jpg`, `r045.jpg`, `r047.jpg` nên phải xóa bỏ; (3) bỏ sót các vật thể nhỏ ở xa như `person` tại `r015.jpg`, `r053.jpg` hay `car` tại `r029.jpg`, `r059.jpg`; và (4) khung box `car` bị nới rộng dư hoặc lệch biên như ở `r045.jpg` (`xbr` thu từ 47 về 35) và `r075.jpg` (`xtl` mở từ 181 sang 174). Một trường hợp khó quyết định là phân biệt người đang đạp xe (phải xóa) với người đi bộ đứng sát xe đạp ở góc xa độ phân giải 480×300 (như tại `r011.jpg` và `r033.jpg`), vì khung xe đạp mảnh dễ lẫn vào nền đường nên phải phóng to kiểm tra tư thế chân và bánh xe trước khi quyết định xóa; ngoài ra còn có các box `car` sát mép trái bị cắt xén mạnh như ở `r027.jpg` (rộng 7 px) và `r067.jpg` (rộng 18 px) cũng cần cân nhắc xóa do quá hẹp.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 64.2

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 47.6 | 61.6 | 33.6 | 80.4 |
| synth_only | 31.3 | 39.1 | 23.5 | 95.5 |

Khi chỉ huấn luyện trên ảnh mô phỏng (`synth_only`), model đạt AP50 trên tập synth rất cao (95.5) nhưng tụt mạnh xuống 31.3 khi đánh giá trên ảnh thật, tạo ra domain gap lên tới 64.2 điểm AP50. Quan sát `results/synth_only_misses.jpg` và dự đoán trên tập test, ở ảnh `r028.jpg` model bỏ sót tới 17 đối tượng (13 `car` và 4 `person`) ở khoảng cách xa hoặc bị che khuất. Nguyên nhân chính là sự khác biệt về ánh sáng, độ tương phản, kết cấu bề mặt và mật độ bối cảnh giao thông giữa ảnh mô phỏng CARLA (sạch, sắc nét, ít nhiễu) so với ảnh đường phố thật ngoài đời.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

- **Lượt 1 (`thu1`):** Giả thuyết rằng bổ sung 200 ảnh mô phỏng vào 30 ảnh thật sẽ giúp model học thêm đặc trưng `car` và `person` để tăng AP50 thật. Kết quả AP50 thật tăng từ 47.6 (`real_only`) lên 53.0 (`car`: 68.5, `person`: 37.5). Quyết định: thử giảm số lượng ảnh synth xuống 100 để kiểm tra xem có giảm bớt sự lệch phân phối sang domain synth hay không.
- **Lượt 2 (`thu2`):** Giả thuyết rằng giảm `synth.count` từ 200 xuống 100 sẽ cân bằng hơn giữa ảnh thật và ảnh mô phỏng. Kết quả AP50 thật tăng nhẹ lên 53.9 (`person` tăng từ 37.5 lên 39.8). Quyết định: giữ mức 100 ảnh synth và thử thêm augmentation đơn giản.
- **Lượt 3 (`thu3`):** Giả thuyết rằng bật lật ngang (`fliplr: 0.5`) sẽ tăng đa dạng góc nhìn mà không làm biến dạng vật thể. Kết quả AP50 thật tăng mạnh lên 58.0 (`car`: 68.3, `person`: 47.7). Kiểm tra `results/thu3_batch.jpg` cho thấy các box vẫn khớp sát vật thể sau khi lật. Quyết định: thử kết hợp thêm augmentation nâng cao.
- **Lượt 4 (`thu4`):** Giả thuyết rằng thêm `mosaic: 0.5` và `mixup: 0.2` sẽ giúp tăng đa dạng ngữ cảnh và giảm domain gap. Tuy nhiên kết quả AP50 thật đạt 53.7, thấp hơn `thu3` (58.0) do ghép/trộn ảnh trên tập dữ liệu nhỏ với 400 iterations làm nhiễu đặc trưng của `person` (tụt từ 47.7 xuống 38.3).

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 47.6 | 61.6 | 33.6 | 54.6 | 73.2 | 80.4 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 31.3 | 39.1 | 23.5 | 25.4 | 78.6 | 95.5 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 58.0 | 68.3 | 47.7 | 55.4 | 80.9 | 98.1 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 53.9 | 67.9 | 39.8 | 53.8 | 77.8 | 100.0 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 53.7 | 69.1 | 38.3 | 58.5 | 73.8 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 53.0 | 68.5 | 37.5 | 50.8 | 78.6 | 99.7 |

Cấu hình được chọn là **`thu3`** (30 ảnh thật + 100 ảnh mô phỏng + `fliplr: 0.5`), đạt AP50 thật là **58.0**, tăng **+10.4 điểm AP50** so với baseline `real_only` (47.6). Một giới hạn của cách làm này là việc so sánh và chọn cấu hình đều thực hiện trên cùng một tập 24 ảnh thật (`test_real`), nên kết quả có thể bị quá khớp (overfit) vào tập test nhỏ này và chưa phản ánh đầy đủ khả năng tổng quát hóa trên dữ liệu thực tế mới.
