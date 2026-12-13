# LLM Usage Log — Austin Animal Center (CSC17104 Final Project)

> **Khai báo sử dụng LLM (CSC17104 §6).** Nhật ký ghi rõ công cụ được dùng ở từng bước, từ tra cứu phương pháp và kiểm tra thống kê đến hỗ trợ viết mã, dựng biểu đồ và biên tập notebook. Phần của mỗi thành viên nêu cách áp dụng hoặc kiểm chứng kết quả.

---

## Bảng tổng hợp các lần sử dụng chính

| # | Giai đoạn | Thành viên | Công cụ | Nội dung tra cứu / hỏi | Cách áp dụng và kiểm chứng kết quả |
|---|---|---|---|---|---|
| 1 | Tổng hợp notebook và chấm thử bài | Cao Tấn Hoàng Huy — 23127051 | **Codex** | Gộp notebook, chỉnh mã và diễn giải. Đóng vai giám khảo để nhận xét biểu đồ, mạch kể chuyện và đề xuất vận hành. | Khôi phục các bước EDA và làm sạch đã bị lược. Ghi rõ mỗi câu hỏi dẫn đến quyết định gì và đưa các điều kiện áp dụng quan trọng vào kết luận. |
| 2 | Kiểm định mô hình và mô phỏng cảnh báo (§4.6) | Cao Tấn Hoàng Huy — 23127051 | **Codex** | Hỗ trợ chọn đặc trưng từ EDA, kiểm tra rò rỉ và so sánh bốn quy tắc cảnh báo theo tuần. | Kiểm thử trên các ID chưa gặp. So sánh trên cùng **38 tuần** và **1.832 cảnh báo** mỗi phương án. Mô hình chung phát hiện **975 ca** ở trên 30 ngày, hơn quy tắc loài × tuổi **75 ca**. |
| 3 | Phân tích ca ở lâu và mùa tiếp nhận mèo con (§4.7–§4.8) | Cao Tấn Hoàng Huy — 23127051 | **Codex** | Hỗ trợ tính tỷ trọng ngày theo dõi, vẽ đường tích lũy và dựng heatmap tiếp nhận theo năm và tháng. | Dùng mức tập trung ngày theo dõi để chọn hồ sơ cần rà trước. Dùng việc tháng 5 đứng đầu **3 trong 4 năm** để đề xuất chuẩn bị foster từ tháng 4. |
| 4 | EDA cột numeric & kiểm toán chất lượng (§§1.3–1.6, §2) | Tạ Bỉnh Phong — 24127100 | **Codex** | Research cách kiểm tra chéo timestamp bị đảo giữa bảng ghép và bảng nguồn; đối chiếu công thức tính tuổi, đơn vị ngày/tuần/tháng/năm và kiểm tra phân nhóm Spearman | Viết code đối soát: phát hiện 497 dòng đảo giờ vào/ra, 76.885 dòng `dob_monthyear` bị lặp, `intake_number` đếm ngược 100%, và 179 ca tháng 3/2018 bị khuyết trong bản 2018 (đối chiếu qua bản 2024). |
| 5 | Phân tích thống kê §4.4–4.5 | Tạ Bỉnh Phong — 24127100 | **Antigravity** | Research lý thuyết chuẩn hóa trực tiếp trên tập giao chung (common-support), bootstrap theo cụm `animal_id` để tránh trùng lặp cá thể, và kiểm tra độ nhạy khi thời điểm xuất trại mơ hồ | Tham khảo hướng dẫn cú pháp `np.bincount` để tính trọng số cụm nhanh và chính xác; đối chiếu lại từng bảng tổng hợp thủ công trên `valid_df` (79.139 dòng) để xác nhận khoảng tin cậy 95%. |
| 6 | Web demo minh họa mô hình §4.6 | Tạ Bỉnh Phong — 24127100 | **Antigravity** | Tham khảo cách dựng ứng dụng FastAPI để minh họa mô hình §4.6 trong buổi bảo vệ. | Đối chiếu chỉ số hiển thị trên web demo với kết quả trong notebook. |
| 7 | EDA cột categorical (§3) & câu hỏi §4.1–§4.3 | Dư Hoài Phúc — 24127104 | *[Tự điền công cụ]* | *[Tự điền nội dung hỏi khi làm EDA categorical & §4.1–§4.3]* | *[Tự điền cách kiểm chứng và chỉnh sửa]* |

---

## Chi tiết sử dụng LLM của Cao Tấn Hoàng Huy (`23127051`)

**Công cụ sử dụng** - Codex

### 1. Tổng hợp notebook và chấm thử bài

- **Nội dung tìm hiểu** - Cách nối kết quả khám phá và làm sạch dữ liệu với từng câu hỏi. Cách trình bày đầu vào, phương pháp, biểu đồ và kết luận để người đọc lần được từ kết quả về mẫu phân tích. Ở lượt chấm thử, Codex được yêu cầu chỉ rõ chỗ dễ mất điểm, nhất là khi biểu đồ trả lời được câu hỏi nhưng phần diễn giải chưa cho thấy ai sẽ dùng kết quả và quyết định việc gì.
- **Cách áp dụng và kiểm chứng** - Đưa lại các bước EDA và làm sạch bị lược trong bản gộp đầu, rồi rà phần mở đầu và kết luận của tám câu hỏi. Ở §4.6, điều kiện cập nhật trạng thái rời AAC và độ trễ trung vị khoảng **79 giờ** được đặt cạnh kết quả mô phỏng. Phần cuối bài nối ba phát hiện với ba hành động, còn các bảng kiểm tra dài được chuyển xuống phụ lục.

### 2. Kiểm định mô hình và mô phỏng cảnh báo (§4.6)

- **Nội dung tìm hiểu** - Cách dùng kết quả EDA để chọn đặc trưng có sẵn lúc tiếp nhận, nhận diện cột có thể làm rò rỉ thông tin từ tương lai và chia dữ liệu theo thời gian với khoảng đệm nhãn 30 ngày. Codex cũng hỗ trợ tìm hiểu vì sao Average Precision phù hợp khi chỉ khoảng **16,9%** ca kéo dài trên 30 ngày, và cách dùng bootstrap theo cụm tuần liên tiếp để ước lượng độ bất định của chênh lệch giữa hai quy tắc.
- **Cách áp dụng và kiểm chứng** - Rà 41 cột gốc, giữ 10 đặc trưng có sẵn lúc tiếp nhận và kiểm thử trên các ID chưa gặp. Gradient boosting đạt AP **0,402**, so với **0,305** của logistic regression. Hai quy tắc đối chứng được chạy thêm để so sánh với hai cách xếp hạng bằng mô hình. Trên cùng **38 tuần** và **1.832 cảnh báo** mỗi phương án, chỉ xét các ca chưa ghi nhận rời AAC lúc phát cảnh báo, mô hình chung phát hiện **975 ca**, nhiều hơn quy tắc loài × tuổi **75 ca**. Chênh lệch được kiểm tra theo quý, với khoảng bootstrap 95% từ **23 đến 121 ca phát hiện thêm**.

### 3. Phân tích ca ở lâu và mùa tiếp nhận mèo con (§4.7-§4.8)

- **Nội dung tìm hiểu** - Ở §4.7, tìm cách trình bày đồng thời tỷ trọng số ca và tỷ trọng số ngày theo dõi, rồi dùng đường tích lũy để xem số ngày tập trung vào nhóm ca dài đến mức nào. Ở §4.8, tìm cách dùng heatmap năm × tháng để kiểm tra đỉnh mùa có lặp lại qua các năm và so sánh số lượt trên mỗi ngày để tính đến độ dài tháng.
- **Cách áp dụng và kiểm chứng** - Ở §4.7, giới hạn mỗi lượt ở 60 ngày và đối chiếu với cách tính không giới hạn. Trong nhóm mèo hoang có kết quả được ghi nhận, **22,3%** lượt kéo dài trên 30 ngày và chiếm **73,0%** tổng số ngày theo dõi đã giới hạn. Kết quả giúp ưu tiên rà hồ sơ. Việc quy đổi sang nhu cầu chỗ nuôi cần bổ sung lịch sử vị trí để tách thời gian tại trung tâm và thời gian foster. Ở §4.8, đối chiếu đỉnh của từng năm với trung vị theo tháng. Tháng 5 đứng đầu **3 trong 4 năm**, làm căn cứ đề xuất chuẩn bị foster từ tháng 4.

---

## Chi tiết quá trình sử dụng của Tạ Bỉnh Phong (Antigravity & Codex)

### 1. Research phương pháp và kiểm tra chéo dữ liệu số (§§1.3–1.6, §2)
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

### 3. Web demo minh họa mô hình §4.6
- **Công cụ:** Antigravity.
- **Nội dung tìm hiểu.** Cách dựng ứng dụng FastAPI minh họa mô hình §4.6 cho buổi bảo vệ.
- **Cách áp dụng và kiểm chứng.** Đối chiếu các chỉ số hiển thị trên web demo với kết quả trong notebook.

---

## Phần ghi chú dành cho Dư Hoài Phúc

- **Dư Hoài Phúc (`24127104`):** *[Điền chi tiết các lần dùng LLM (nếu có) cho phần EDA cột categorical và các câu §4.1–§4.3.]*
