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
| 7 | EDA biến phân loại (§3) và so sánh kết cục chó, mèo (§4.1) | Dư Hoài Phúc — 24127104 | **Codex** | Hỗ trợ viết và sửa notebook Python, giải thích mẫu số của các tỷ lệ, so sánh kết cục theo loài và loại tiếp nhận. | Chạy notebook trên CSV gốc, đối chiếu bảng đếm với tỷ lệ theo nhóm, kiểm tra độ nhạy khi bỏ trùng và tính khoảng bootstrap theo mã con vật. |
| 8 | Kết cục theo mốc 30/60 ngày và các lượt đi lạc kéo dài (§4.2–§4.3) | Dư Hoài Phúc — 24127104 | **Codex** | Hỗ trợ ghép sự kiện theo mã con vật, xác định mẫu theo dõi chung và dựng biểu đồ thời gian đến kết cục. | Chạy notebook phân tích trên ba CSV, đối chiếu số lượt với tỷ lệ theo loài, rồi rà lại kết quả trong notebook tích hợp. Đến ngày 60, Adoption được ghi nhận ở **30,2%** lượt mèo và **42,2%** lượt chó. Trong **2.031** lượt mèo kéo dài trên 60 ngày đã ghép được kết cục, **1.859** kết thúc bằng Adoption. |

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

## Chi tiết sử dụng LLM của Dư Hoài Phúc (`24127104`)

**Công cụ sử dụng** — Codex. Mục 1–2 ghi lại lần phân tích ban đầu trên 79.672 dòng của bảng ghép gốc. Mục 3–4 ghi lại lần tiếp tục nghiên cứu luồng Stray, đối chiếu với các bảng và biểu đồ đã chạy trong notebook tích hợp.

### 1. Kiểm tra chất lượng và trình bày biến phân loại (§3)

- **Nội dung trao đổi.** Yêu cầu Codex tham khảo notebook numeric để xây dựng EDA phân loại và giải thích các chỉ số khó đọc. Chẳng hạn, với ngưỡng hiếm dưới 1% tổng số dòng, một chỉ số đếm số **nhãn** hiếm, còn chỉ số kia đo tỷ lệ **dòng** mang các nhãn đó. Theo góp ý trong quá trình đọc, Codex chỉnh tiêu đề và trục biểu đồ sang tiếng Anh, giữ phần diễn giải bằng tiếng Việt và bổ sung kiểm tra ngoại lệ cho biểu đồ thời gian lưu trú.
- **Cách kiểm chứng.** Đối chiếu các bản ghi cùng mã con vật và thời điểm vào. Có 35 bản sao hoàn toàn. Sau khi bỏ các bản sao này, khóa của A672744 vẫn còn hai bản ghi khác nhau về loại tiếp nhận và nơi tìm thấy. Notebook giữ dữ liệu gốc cho EDA và tính lại tỷ lệ nhận nuôi khi chỉ giữ dòng đầu mỗi khóa. Với thời gian lưu trú, notebook đếm riêng các điểm ngoài ngưỡng 1,5 × IQR của từng loài để người đọc biết những điểm nào bị ẩn trên biểu đồ hộp.
- **Điều rút ra từ bảng.** Khoảng 82,6% lượt Adoption thiếu `outcome_subtype`, trong khi tất cả lượt Transfer đều có ghi trường này. Nếu chỉ giữ dòng đủ subtype, phép so sánh sẽ loại phần lớn lượt Adoption nhưng giữ nguyên nhóm Transfer. Vì vậy, báo cáo tỷ lệ thiếu trong từng kết cục có ý nghĩa hơn một tỷ lệ thiếu chung.

### 2. So sánh kết cục giữa mèo và chó (§4.1)

- **Nội dung trao đổi.** Yêu cầu phần nhận xét giải thích điều gì thay đổi khi phân tầng theo loại tiếp nhận. Codex hỗ trợ lập bảng số lượt và tỷ lệ nhận nuôi, dùng các lượt có kết cục đã biết trong từng nhóm làm mẫu số.
- **Cách kiểm chứng và diễn giải.** Trong bảng gốc, tỷ lệ nhận nuôi của mèo khoảng 42,9%, của chó khoảng 45,4%. Khi chỉ xét lượt đi lạc (Stray), tỷ lệ tương ứng là 38,2% và 46,7%. Với lượt chủ giao lại (Owner Surrender), chiều chênh lệch đổi lại, ở mức 64,7% và 57,5%. Do đó, dùng riêng tỷ lệ chung để mô tả mọi hình thức tiếp nhận sẽ che mất khác biệt giữa các nhóm. Notebook còn lấy mẫu lại 500 lần theo mã con vật để giữ các lượt của cùng cá thể đi cùng nhau. Khoảng bootstrap 95% cho chênh lệch thô mèo trừ chó là từ −3,27 đến −1,73 điểm phần trăm.

Ở bản tích hợp, khoảng 95% cho chênh lệch Adoption trong nhóm Stray dùng 2.000 lần lấy mẫu theo ID. Chênh lệch mèo trừ chó là −8,49 điểm phần trăm, với khoảng từ −9,32 đến −7,62. Khi dùng tập ghép lọc chặt hơn, chênh lệch là −8,34 điểm phần trăm.

### 3. Kết cục ghi nhận trong 30 và 60 ngày (§4.2)

- **Nội dung trao đổi.** Codex hỗ trợ đối soát thời điểm tiếp nhận và kết cục với hai bảng sự kiện nguồn, dựng dòng thời gian theo mã con vật và chọn cùng một mẫu số cho mốc 30 và 60 ngày. Mẫu gồm các lượt tiếp nhận chó và mèo đi lạc có đủ cửa sổ theo dõi 60 ngày. Các lượt chưa ghép được, ghép mơ hồ hoặc có bản ghi kết cục trống vẫn nằm trong mẫu số.
- **Cách kiểm chứng.** Đối chiếu số lượt với tỷ lệ trên 22.762 lượt mèo và 31.362 lượt chó trong notebook tích hợp. Adoption tăng từ 18,6% ở ngày 30 lên 30,2% ở ngày 60 với mèo, và từ 37,5% lên 42,2% với chó. Bản tích hợp còn so sánh hai cách xử lý kết cục trùng thời điểm tái tiếp nhận. Chênh lệch tuyệt đối lớn nhất giữa hai cách là 0,003 điểm phần trăm trên các tỷ lệ được so sánh.

### 4. Thời gian đến kết cục của các lượt đi lạc đã ghép (§4.3)

- **Nội dung trao đổi.** Codex hỗ trợ dùng chung ngưỡng 30 và 60 ngày cho hai loài, vẽ đường tỷ lệ lượt vượt từng mốc và lập bảng kết cục của nhóm trên 60 ngày. Codex cũng hỗ trợ biên tập biểu đồ và bản tóm tắt tiếng Anh, ghi rõ mẫu số và phạm vi lịch sử.
- **Cách kiểm chứng.** Đọc độ dài lượt trên tập ghép được đúng một kết cục đã ghi loại. Có 8,9% lượt mèo và 5,2% lượt chó vượt 60 ngày. Trong 2.031 lượt mèo vượt mốc này, 1.859 lượt kết thúc bằng Adoption. Bản tích hợp đối chiếu tỷ lệ với quy tắc ghép ban đầu và với tập đủ cửa sổ 60 ngày. Khoảng thời gian từ tiếp nhận đến kết cục có thể bao gồm thời gian foster, vì vậy cần thêm lịch sử vị trí và trạng thái đủ điều kiện nhận nuôi để tìm nguyên nhân chờ lâu.

Codex hỗ trợ đối chiếu nhật ký này với các ô kết quả và soạn bản nháp phản tư của Phúc trong notebook tích hợp.
