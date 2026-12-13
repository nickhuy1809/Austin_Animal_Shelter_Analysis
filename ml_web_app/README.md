# Ứng dụng minh họa mô hình Học máy §4.6 — Dự đoán nguy cơ lưu trú >30 ngày

Ứng dụng web tương tác minh họa mô hình Học máy trong mục **§4.6** của `notebooks/Austin_Animal_Center_EDA.ipynb`: dự đoán và xếp hạng các hồ sơ thú cưng có nguy cơ lưu trú **trên 30 ngày** ngay tại thời điểm tiếp nhận, bảo đảm không rò rỉ dữ liệu hậu kiểm (zero data leakage) và đồng bộ hoàn toàn số liệu với notebook (**AP 0.402**, **975** vs **900** ca phát hiện ở mô phỏng 38 tuần).

## Thành phần chính
- `train_model.py`: Tự động gọi `src/data_loader.py` (`build_clean_linked_table(export_clean_csv=True)`) từ 3 tệp CSV gốc trong `data/raw/` (tự tải từ Kaggle v1 kèm kiểm tra SHA-256 nếu chưa có, đồng thời xuất `data/processed/aac_intakes_outcomes_clean.csv`). Huấn luyện đúng pipeline §4.6 (`intake_month` dạng số nguyên, `OrdinalEncoder` chuẩn của notebook) trên 64.248 lượt (`50.434` train, `12.646` test, `11.773` Unseen IDs) và xuất `artifacts/model_bundle.joblib` + `artifacts/dashboard_data.json`.
- `app.py`: Backend FastAPI cung cấp các API dự đoán đơn lẻ (`/api/predict`), mô phỏng phân bổ theo tuần (`/api/simulate` hỗ trợ chọn từng quy tắc), dự đoán hàng loạt từ tệp CSV (`/api/batch_predict`) và tải tệp CSV mẫu (`/api/sample_csv`), có kiểm tra khớp phiên bản `scikit-learn`.
- `requirements.txt`: Ghim chính xác phiên bản thư viện đã kiểm thử (`scikit-learn==1.7.2`, `numpy==1.26.4`, `pandas==2.3.2`, `joblib==1.4.2`) để tránh lỗi deserialize `model_bundle.joblib` trên phiên bản sklearn khác.
- `static/`: Giao diện web (`HTML/CSS/JS` + `Chart.js`) gồm 3 tab trình chiếu.

## Cách chạy (Windows PowerShell)

```powershell
cd ml_web_app
pip install -r requirements.txt
.\run_app.ps1
```

Hoặc tạo lại artifact cho phiên bản `scikit-learn` hiện tại trước khi chạy:

```powershell
cd ml_web_app
python train_model.py
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Sau đó mở trình duyệt tại **http://127.0.0.1:8000**.
