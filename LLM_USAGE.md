# LLM Usage Log — Austin Animal Center (CSC17104 Final Project)

> **Nguyên tắc trung thực học thuật (CSC17104 §6):** Nhóm chỉ sử dụng các công cụ LLM như một trợ lý tra cứu lý thuyết (research), hướng dẫn kỹ thuật/cú pháp thư viện, và hỗ trợ kiểm tra chéo thống kê/logic code. Toàn bộ câu hỏi nghiên cứu, quy trình làm sạch, phân tích số liệu và kết luận đều do thành viên tự thực hiện và đối chiếu trực tiếp trên dữ liệu thật.  
> **Lưu ý trước khi nộp:** Cao Tấn Hoàng Huy (`23127051`) và Dư Hoài Phúc (`24127104`) bổ sung thêm nhật ký sử dụng LLM cá nhân (nếu có) ở các mục bên dưới.

---

## Bảng tổng hợp các lần sử dụng chính

| # | Giai đoạn | Thành viên | Công cụ | Nội dung tra cứu / hỏi | Cách áp dụng và kiểm chứng kết quả |
|---|---|---|---|---|---|
| 1 | Tổng hợp notebook & câu hỏi phụ trách | Cao Tấn Hoàng Huy — 23127051 | *[Tự điền công cụ]* | *[Tự điền nội dung hỏi khi tổng hợp notebook / đối chiếu nguồn]* | *[Tự điền cách kiểm chứng và chỉnh sửa]* |
| 2 | EDA cột numeric & kiểm toán chất lượng (`AAC_Phan_Tich_Numeric.ipynb`) | Tạ Bỉnh Phong — 24127100 | **Codex** | Research cách kiểm tra chéo timestamp bị đảo giữa bảng ghép và bảng nguồn; đối chiếu công thức tính tuổi, đơn vị ngày/tuần/tháng/năm và kiểm tra phân nhóm Spearman | Viết code đối soát: phát hiện 497 dòng đảo giờ vào/ra, 76.885 dòng `dob_monthyear` bị lặp, `intake_number` đếm ngược 100%, và 179 ca tháng 3/2018 bị khuyết trong bản 2018 (đối chiếu qua bản 2024). |
| 3 | Phân tích thống kê §4.4–4.5 | Tạ Bỉnh Phong — 24127100 | **Antigravity** | Research lý thuyết chuẩn hóa trực tiếp trên tập giao chung (common-support), bootstrap theo cụm `animal_id` để tránh trùng lặp cá thể, và kiểm tra độ nhạy khi thời điểm xuất trại mơ hồ | Tham khảo hướng dẫn cú pháp `np.bincount` để tính trọng số cụm nhanh và chính xác; đối chiếu lại từng bảng tổng hợp thủ công trên `valid_df` (79.139 dòng) để xác nhận khoảng tin cậy 95%. |
| 4 | Kiểm tra chống rò rỉ & hỗ trợ mô phỏng tuần §4.6 (câu chính của Cao Tấn Hoàng Huy) | Tạ Bỉnh Phong — 24127100 | **Antigravity** | Research tiêu chí đánh giá khi lớp mất cân bằng (Average Precision vs. Accuracy/ROC-AUC ở tỷ lệ nền 16,9%), thiết kế time-embargo 30 ngày, tập kiểm thử unseen IDs và cấu trúc `ColumnTransformer` + `HistGradientBoostingClassifier` | Tự kiểm soát danh sách 41 cột bằng `assert` để bảo đảm chỉ giữ đúng 10 đặc trưng lúc tiếp nhận; đối chiếu kết quả CV (AP 0,445) và unseen IDs (AP 0,402) cùng mô phỏng 38 tuần (1.832 cảnh báo). |
| 5 | EDA cột categorical (§3) & câu hỏi phụ trách | Dư Hoài Phúc — 24127104 | *[Tự điền công cụ]* | *[Tự điền nội dung hỏi khi làm EDA categorical & câu phụ trách]* | *[Tự điền cách kiểm chứng và chỉnh sửa]* |

---

## Chi tiết quá trình sử dụng của Tạ Bỉnh Phong (Antigravity & Codex)

### 1. Research phương pháp và kiểm tra chéo dữ liệu số (`AAC_Phan_Tich_Numeric.ipynb`)
- **Công cụ:** Codex.
- **Nội dung tìm hiểu:**
  - Cách nhận diện nghịch đảo dấu khi gộp dữ liệu (Simpson's paradox) bằng tương quan hạng Spearman theo phân nhóm.
  - Cách phát hiện sai lệch quy đổi đơn vị tuổi (5 tuần = 35 ngày so với 1 tháng = 30 ngày) và cách kiểm tra tính nhất quán giữa `age_upon_intake_(days)` với `date_of_birth`.
  - Cách thiết kế quy trình đối chiếu khóa (`animal_id`, `intake_datetime`) giữa file ghép của Kaggle và hai bảng sự kiện gốc để xác minh hiện tượng cắt cụt dữ liệu (right-censoring) cuối kỳ.
- **Cách áp dụng & kiểm chứng:** Sau khi hiểu nguyên lý từ phần hướng dẫn, mình tự triển khai kiểm tra trên `aac_intakes_outcomes.csv` và xác nhận bằng số liệu thực: `35` dòng trùng hoàn toàn, `1` dòng xung đột khóa (`A672744`), `497` ca đảo giờ vào/ra (làm sai lệch 10/13 ca lưu trú >1.000 ngày), và `179` ca tháng 3/2018 thực chất rời trại sau mốc 03/04/2018 (trong đó `128` ca >30 ngày).

### 2. Hướng dẫn thống kê cho §4.4 & §4.5
- **Công cụ:** Antigravity.
- **Nội dung tìm hiểu:**
  - Sự khác nhau giữa phân tích thời gian chờ trên nhóm *đã nhận nuôi* (Part A) và xác suất nhận nuôi trong 30/60 ngày trên *toàn bộ đoàn hệ* (Part B) để tránh sai lệch chọn mẫu (selection bias).
  - Cách tính ước lượng chuẩn hóa theo nhóm tuổi trên vùng giao chung (common support) và bootstrap theo cụm `animal_id` để giữ nguyên cấu trúc lặp lại của cùng một cá thể.
- **Cách áp dụng & kiểm chứng:** Tự viết hàm chuẩn hóa và bootstrap bằng `np.bincount`, đồng thời kiểm tra lại bằng cách đối chiếu trực tiếp tỷ lệ thô từng tầng tuổi/màu lông và kiểm tra độ nhạy khi thay đổi mốc thời gian.

### 3. Hướng dẫn thiết kế Pipeline ML (§4.6)
- **Công cụ:** Antigravity.
- **Nội dung tìm hiểu:**
  - Giải thích cơ sở toán học của **Average Precision (AP)** khi tỷ lệ lưu trú >30 ngày chỉ đạt ~16,9% và bài toán thực tế là xếp hạng ưu tiên top 15% mỗi tuần.
  - Cách thiết kế `GridSearchCV` với các fold mở rộng theo thời gian (expanding window) kèm khoảng đệm nhãn 30 ngày (30-day label embargo) và lọc bỏ các `animal_id` đã xuất hiện trong tập train khỏi tập kiểm định/kiểm thử.
  - Cách dựng ứng dụng FastAPI minh họa trực tiếp mô hình §4.6 cho buổi bảo vệ.
- **Cách áp dụng & kiểm chứng:** Tự kiểm tra toàn bộ 41 cột gốc bằng khẳng định tập hợp (`assert`), loại bỏ hoàn toàn 31 cột hậu kiểm/dư thừa/thứ tự ngược (`intake_number`), chạy kiểm định lại mô hình và đối soát toàn bộ chỉ số giữa notebook và web app (`AP = 0.401–0.402`, mô phỏng 38 tuần ở ngưỡng 15%).

---

## Phần ghi chú dành cho Thành viên 1 & Dư Hoài Phúc

- ****Cao Tấn Hoàng Huy (`23127051`)**:** *[Điền chi tiết các lần dùng LLM (nếu có) cho phần tổng hợp notebook, đối chiếu tài liệu nguồn và các câu phụ trách.]*
- **Thành viên 3 (`Dư Hoài Phúc — 24127104`):** *[Điền chi tiết các lần dùng LLM (nếu có) cho phần EDA cột categorical và các câu phụ trách.]*
