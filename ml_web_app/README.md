# Ứng dụng minh họa mô hình Học máy §4.6 — Dự đoán nguy cơ lưu trú >30 ngày

Ứng dụng web tương tác minh họa mô hình Học máy trong mục **§4.6** của `Austin_Animal_Center_EDA.ipynb`: dự đoán và xếp hạng các hồ sơ thú cưng có nguy cơ lưu trú **trên 30 ngày** ngay tại thời điểm tiếp nhận, bảo đảm không rò rỉ dữ liệu hậu kiểm (zero data leakage).

## Thành phần chính
- `train_model.py`: Đọc `../aac_intakes_outcomes_clean.csv`, tái tạo đúng tập dữ liệu §4.6 (chia theo thời gian kèm khoảng đệm 30 ngày và tập kiểm thử Unseen IDs), huấn luyện `HistGradientBoostingClassifier`, `LogisticRegression`, `DummyClassifier` và xuất `artifacts/model_bundle.joblib` + `artifacts/dashboard_data.json`.
- `app.py`: Backend FastAPI cung cấp các API dự đoán đơn lẻ (`/api/predict`), mô phỏng phân bổ theo tuần (`/api/simulate`), dự đoán hàng loạt từ tệp CSV (`/api/batch_predict`) và tải tệp CSV mẫu (`/api/sample_csv`).
- `static/`: Giao diện web (`HTML/CSS/JS` + `Chart.js`) gồm 3 phần:
  1. **Dự đoán một hồ sơ (Ngày tiếp nhận):** 4 hồ sơ minh họa có sẵn, nhập 10 đặc trưng lúc tiếp nhận, đối chiếu xác suất với `Logistic Regression` và quy tắc `Loài × Tuổi`, biểu đồ mức ảnh hưởng của từng biến và gợi ý xử lý.
  2. **Mô phỏng phân bổ theo tuần (38 tuần):** Thay đổi tỷ lệ ưu tiên kiểm tra (5%–35%), bật/tắt lọc hồ sơ còn ở trại lúc chốt tuần, đối chiếu danh sách từng tuần giữa Mô hình tổng quát và Quy tắc Loài × Tuổi.
  3. **Dự đoán từ tệp CSV & Đánh giá mô hình (§4.6):** Tải tệp CSV mẫu 25 hồ sơ hoặc nạp tệp CSV mới để xếp hạng ưu tiên và tải xuống kết quả, kèm biểu đồ đường cong Precision–Recall, Permutation Importance và bảng kiểm tra chống rò rỉ 41 biến gốc.

## Cách chạy (Windows PowerShell)

```powershell
cd d:\projects\ProgramingDS\Project\ml_web_app
.\run_app.ps1
```

Hoặc chạy thủ công:

```powershell
cd d:\projects\ProgramingDS\Project\ml_web_app
python train_model.py
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Sau đó mở trình duyệt tại **http://127.0.0.1:8000**.
