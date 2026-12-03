# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** yolo26n.pt
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh với 56 car, 9 truck, 9 pedestrian. 
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** py tools/al.py init --seed 42 
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) không

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.667 | 0.612 | 0.811 | 0.698 | 0.785 | 0.488 | 0.728 |
| round0 | 20 | 0.568 | 0.690 | 0.662 | 0.676 | 0.774 | 0.256 | 0.673 |
| round1 | 35 | 0.570 | 0.663 | 0.797 | 0.724 | 0.821 | 0.204 | 0.685 |
| round2 | 50 | 0.619 | 0.689 | 0.838 | 0.756 | 0.852 | 0.255 | 0.750 |

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.


## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15/15 | 57 / 0 / 1 / 4 / 1  | d19_177 (điểm 0,869)  |
| round2 | 15/15 | 34 / 0 / 0 / 3 / 5  | d19_062 (điểm 0,759) |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có)

  | AP50 | Baseline | Vòng 2 | Thay đổi |
  |---|---:|---:|---:|
  | car | 0,785 | 0,852 | +0,067 |
  | truck | 0,488 | 0,255 | −0,233 |
  | pedestrian | 0,728 | 0,750 | +0,022 |
  | mAP50 | 0,667 | 0,619 | −0,048 |

  Sau vòng 2, model tốt hơn baseline ở `car`, nhỉnh hơn một chút ở `pedestrian` và kém hơn nhiều ở `truck`. Vì `truck` giảm mạnh nên mAP50 thấp hơn baseline. Từ vòng 0 đến vòng 2, mAP50 tăng từ 0,568 lên 0,619.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?

  `car` cải thiện nhiều nhất. Một lý do có thể là `car` có nhiều ví dụ nhất: 117 box train, so với 10 box `pedestrian` và 4 box `truck`. Số `car` bỏ sót giảm từ 8 ở baseline xuống 2.

  `truck` kém nhất. Có hai lý do có thể: model chỉ được học 4 box `truck`, và nhãn `truck` trong bộ test có lỗi (xem mục 5). Vì vậy, không thể coi toàn bộ mức giảm là do model kém đi.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi)

  - Bỏ sót: ở `d19_266`, model không phát hiện 2 người trong nhóm đứng gần đuôi xe (ở ngưỡng tin cậy 0,25). Họ ở xa, đứng sát nhau và lẫn vào xe cùng hàng cây tối phía sau.
  - Nhận nhầm: ở `d19_253`, model nhận người đang đạp xe ở mép phải là `pedestrian`, độ tin cậy 0,370. Hướng dẫn không tính người đạp xe là `pedestrian`. Có thể model nhầm vì phần thân người rất giống người đi bộ.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?

  Ở vòng 0, tôi dùng danh sách do công cụ tạo với seed 42, trải đều trên 7 đoạn ghi. Các vòng sau, model ưu tiên ảnh nó chưa chắc chắn, nên ảnh tập trung hơn: 6 đoạn ở vòng 1 và 5 đoạn ở vòng 2. Ảnh vòng 1 cũng nhiều vật hơn: 62 box trên 15 ảnh, so với 32 box trên 20 ảnh ở vòng 0. Vòng 2 có 37 box trên 15 ảnh. Hai vòng sau chỉ thêm 2 box `truck`, nên chọn ảnh chưa chắc chắn không bảo đảm bổ sung đủ lớp hiếm. Vì không có nhóm chọn ngẫu nhiên để so sánh, tôi chưa thể kết luận cách chọn này tốt hơn chọn ngẫu nhiên.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?

  Bộ test chỉ có 30 ảnh, 10 ảnh từ mỗi đoạn R04, R05, R06. Kết quả vì vậy có thể không đúng với đường phố, thời tiết hoặc ánh sáng khác. `truck` và `pedestrian` chỉ có 9 box mỗi lớp, nên vài box sai cũng làm AP50 đổi mạnh. Mỗi cấu hình chỉ chạy một seed, nên thay đổi nhỏ có thể do ngẫu nhiên.

  Khi đọc lại lỗi sau vòng 2, tôi thấy bộ test có nhãn sai:

  - `d19_231`: sót 2 `car`.
  - `d19_037`: một pickup bị gán `truck`.
  - `d19_220`: một xe con và một pickup bị gán `truck`.
  - `d19_042`: một xe bị gán `pedestrian`, còn một người bị gán `car`.
  - `d19_253`: một xe tải bị gán `pedestrian`.

  Các lỗi này khiến một số dự đoán đúng bị tính là sai. Tôi giữ nguyên test vì đã thấy kết quả, theo quy tắc của bài. Danh sách có thể chưa đủ, nên điểm từng lớp chỉ có giá trị tham khảo, nhất là `truck` và `pedestrian`.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?

  Tôi dừng ở vòng 2 vì đã hoàn thành các vòng bắt buộc; vòng 3 là tự chọn. Nếu có thêm hai giờ, tôi sẽ soát lại nhãn train, tìm thêm ảnh có `truck` và `pedestrian`, rồi làm vòng 3. Tôi cũng sẽ train với một nhóm ảnh ngẫu nhiên cùng số lượng để so sánh. Với một thí nghiệm mới, tôi sẽ nhờ người khác kiểm tra chéo bộ test trước khi chốt.
