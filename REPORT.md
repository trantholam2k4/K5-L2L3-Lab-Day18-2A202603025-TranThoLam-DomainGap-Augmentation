# Báo cáo Day 18

Mã số: 2A202603025
Link fork GitHub: https://github.com/trantholam2k4/K5-L2L3-Lab-Day18-2A202603025-TranThoLam-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Máy cá nhân Windows (Local) — GPU NVIDIA GeForce RTX 3050 Laptop GPU (4GB)

## 1. Dữ liệu và rà nhãn

* **Tập `test_real` (24 ảnh):** Tổng cộng có **111 `car`, 33 `person`**. So với nhãn gán sẵn (`data/prelabel/test.xml`): giữ nguyên **143**, chỉnh **0**, thêm **1**, xóa **0**. Cụ thể trên ảnh **`r011.jpg`**, đã bổ sung 1 hộp nhãn **`person`** tại tọa độ `(221, 150)` bị nhãn gán sẵn bỏ sót.
* **Tập `real_train` (30 ảnh):** Tổng cộng có **147 `car`, 12 `person`**. So với nhãn gán sẵn (`data/prelabel/train.xml`): giữ nguyên **157**, chỉnh **1**, thêm **1**, xóa **19** (ví dụ: giảm số box từ 8 xuống 7 trên **`r045.jpg`**, từ 4 xuống 2 trên **`r056.jpg`** và **`r061.jpg`**, từ 9 xuống 8 trên **`r058.jpg`**, từ 3 xuống 2 trên **`r060.jpg`**).
* **Lỗi gán nhãn phổ biến và trường hợp khó quyết định:** Lỗi chủ yếu của nhãn gán sẵn trên `real_train` là tạo nhiều dự đoán dư thừa (19 box bị xóa trên các ảnh như `r045.jpg`, `r056.jpg`), kèm 1 box bị lệch vị trí và 1 đối tượng bị sót. Trường hợp khó quyết định là các đối tượng nằm ở vùng rìa hoặc kích thước nhỏ trên các ảnh như `r056.jpg` và `r058.jpg` khi ranh giới vật thể không rõ ràng; nhóm thống nhất chỉ giữ lại các hộp nhãn có hình khối đối tượng nhận diện được rõ ràng để tránh gây nhiễu cho quá trình huấn luyện.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 53.6

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 56.8 | 62.3 | 51.3 | 75.3 |
| synth_only | 46.4 | 48.6 | 44.1 | 100.0 |

Mô hình `synth_only` đạt **100.0** AP50 trên tập mô phỏng nhưng giảm xuống **46.4** AP50 trên tập ảnh thật (chênh lệch **53.6** điểm AP50, Recall trên ảnh thật chỉ đạt **35.4%** dù Precision đạt **92.7%**). Quan sát kết quả dự đoán trong `results/synth_only_misses.jpg` và `results/synth_only_pred.json` trên các ảnh thuộc tập `test_real` (như **`r011.jpg`**, **`r012.jpg`**, **`r013.jpg`**), mô hình bỏ sót nhiều đối tượng cả ở lớp `person` (AP50 đạt **44.1**) lẫn `car` (AP50 đạt **48.6**). Nguyên nhân chính dẫn tới domain gap lớn là sự khác biệt về ánh sáng, màu sắc và kết cấu giữa hai miền dữ liệu: tập 448 ảnh mô phỏng gốc bao gồm cả **336** ảnh ban đêm, mưa và sương mù với bề mặt đồ họa 3D, khác biệt rõ rệt với điều kiện ánh sáng ban ngày ngoài thực tế của tập ảnh thật.

## 3. Quá trình thử nghiệm

Trước khi huấn luyện kết hợp, toàn bộ **336** ảnh mô phỏng thuộc điều kiện ban đêm, trời mưa và sương mù đã được loại bỏ thông qua `experiments/synth_exclude.txt`, giữ lại **112** ảnh mô phỏng ban ngày trời quang để giảm nhiễu khác biệt miền.

1. **Lượt 1 (`exp1_mix60_clean` — `90+60+0`, 500 bước, `freeze=10`):**
   * *Giả thuyết & thay đổi:* Lặp 3 lần 30 ảnh thật (`90` ảnh) trộn với `60` ảnh mô phỏng sạch đã lọc thời tiết xấu, chưa bật augmentation.
   * *Kết quả & quyết định:* AP50 thật đạt **56.6** (tăng **+10.2** điểm so với `synth_only`, Recall tăng từ `35.4%` lên `54.9%`, riêng `car` đạt `63.1` vượt `real_only`), nhưng vẫn thấp hơn `real_only` (`56.8`) 0.2 điểm do thiếu biến đổi màu sắc và hình học nên mô hình dễ khớp cứng vào đặc trưng từng miền. Lượt sau tăng lượng ảnh mô phỏng sạch lên `100` và bật augmentation online cơ bản.
2. **Lượt 2 (`exp2_mix100_online_hsv` — `90+100+0`, 600 bước, `freeze=10`):**
   * *Giả thuyết & thay đổi:* Tăng số ảnh mô phỏng sạch lên `100`, tăng số bước lên `600` và bật augmentation online cơ bản (`fliplr=0.5`, `hsv_h=0.015`, `hsv_s=0.5`, `hsv_v=0.4`, `scale=0.3`, `translate=0.1`) để giảm lệch phân bố màu sắc và tỷ lệ vật thể.
   * *Kết quả & quyết định:* AP50 thật tăng vọt lên **67.9** (vượt `real_only` **+11.1** điểm), `car` đạt **69.7**, `person` tăng từ `51.3` lên **66.1**, Recall đạt **62.5%** và Precision đạt **80.4%**. Lượt sau thử mở khóa sâu hơn (`freeze=6`) kết hợp augmentation nâng cao online (`mosaic`, `mixup`) để kiểm tra khả năng cải thiện thêm.
3. **Lượt 3 (`exp3_mosaic_mixup` — `120+100+0`, 600 bước, `freeze=6`):**
   * *Giả thuyết & thay đổi:* Tăng lặp ảnh thật lên `4` (`120` ảnh), giữ `100` ảnh mô phỏng sạch, hạ `freeze=6` và bật `mosaic=0.8`, `mixup=0.15`, `scale=0.4`.
   * *Kết quả & quyết định:* AP50 thật đạt **62.4** (giảm **5.5** điểm so với `exp2_mix100_online_hsv`, `person` giảm từ `66.1` xuống `57.3`). Quan sát ảnh batch huấn luyện tại `results/exp3_mosaic_mixup_batch.jpg`, việc ghép 4 ảnh (`mosaic=0.8`) làm các box `person` vốn nhỏ bị thu nhỏ thêm và mờ biên khi trộn `mixup`, đồng thời `freeze=6` trên tập chỉ có 30 ảnh thật gốc làm giảm tính ổn định của đặc trưng tầng nông. Lượt sau giữ `freeze=6` nhưng giảm `mosaic=0.5`, tắt `mixup` và thử augmentation nâng cao offline (`style="fda"`, `paste_car`, `paste_person`).
4. **Lượt 4 (`exp4_fda_copypaste` — `120+100+100`, 600 bước, `freeze=6`):**
   * *Giả thuyết & thay đổi:* Tạo thêm `100` bản sao offline từ tập mô phỏng sạch (các ảnh `m002_c1.jpg`, `m003_c1.jpg`, `m005_c1.jpg`, ...) áp dụng đổi phong cách `style="fda"`, `blur=0.8`, `noise=10` và dán thêm vật thể (`paste_car=3`, `paste_person=2`).
   * *Kết quả & quyết định:* AP50 thật chỉ đạt **56.5** (`car` đạt `66.0` nhưng `person` giảm xuống `46.9`). Kiểm tra dữ liệu sau biến đổi trong `datasets/exp4_fda_copypaste/images/m002_c1.jpg`, `m003_c1.jpg` và `results/exp4_fda_copypaste_batch.jpg` cho thấy việc dán thêm nhiều patch vật thể nhân tạo kết hợp `mosaic=0.5` làm xuất hiện các vùng ghép và tỷ lệ box kém tự nhiên so với bối cảnh thật, khiến hiệu năng nhận diện `person` giảm sút. Vì vậy dừng thử nghiệm và chọn cấu hình tốt nhất ở Lượt 2.

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 56.8 | 62.3 | 51.3 | 50.7 | 71.6 | 75.3 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 46.4 | 48.6 | 44.1 | 35.4 | 92.7 | 100.0 |
| exp2_mix100_online_hsv | 90+100+0 | 600 | 480 | 10 | 67.9 | 69.7 | 66.1 | 62.5 | 80.4 | 100.0 |
| exp3_mosaic_mixup | 120+100+0 | 600 | 480 | 6 | 62.4 | 67.4 | 57.3 | 56.2 | 77.1 | 100.0 |
| exp1_mix60_clean | 90+60+0 | 500 | 480 | 10 | 56.6 | 63.1 | 50.1 | 54.9 | 68.1 | 100.0 |
| exp4_fda_copypaste | 120+100+100 | 600 | 480 | 6 | 56.5 | 66.0 | 46.9 | 54.9 | 72.5 | 100.0 |

Cấu hình được chọn là **`exp2_mix100_online_hsv`** (`experiments/exp2_mix100_online_hsv.json`), đạt **67.9** AP50 trên tập thật, tăng **+11.1** điểm AP50 so với baseline `real_only` (**56.8**) và tăng **+21.5** điểm so với `synth_only` (**46.4**), đồng thời duy trì **100.0** AP50 trên tập mô phỏng. Một giới hạn của việc đánh giá và chọn cấu hình này là toàn bộ quá trình so sánh đều thực hiện trên cùng một tập kiểm thử cố định gồm **24 ảnh thật** (`test_real` với 111 `car` và 33 `person`), nên kết quả chọn siêu tham số có nguy cơ bị khớp quá mức (overfit) vào phân bố của 24 ảnh này và cần được kiểm chứng thêm trên một tập kiểm thử thật độc lập lớn hơn.