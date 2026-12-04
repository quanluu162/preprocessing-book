# Báo cáo: so sánh các kỹ thuật và thảo luận

Các chương trước làm từng kỹ thuật một: lý thuyết, code, nhận xét. Chương này đặt
chúng cạnh nhau để trả lời ba câu hỏi:

1. Ở mỗi bước tiền xử lý, các cách làm khác nhau ra sao, và vì sao chọn cách đã chọn
   (mục 1 cho Adult, mục 2 cho IMDB).
2. Những kết quả nào lặp lại ở cả hai tập dữ liệu, và chúng nói gì về việc tiền xử lý
   nói chung (mục 3).
3. Kết quả đáng tin tới đâu (mục 4 và 5).

Mọi con số ở đây lấy từ output đã lưu trong các notebook, không chạy lại gì mới. Mỗi
bảng ghi mục gốc để đối chiếu. Quy ước: "điểm" là điểm phần trăm (accuracy 0,860 so với
0,845 là hơn 1,5 điểm).

## 1. Phần (a): dữ liệu bảng Adult

Adult có 32.561 người, 6 cột số và 8 cột phân loại; nhãn `>50K` chiếm 24%. Chương 1
cho ba phát hiện dẫn đường cho mọi lựa chọn bên dưới:

- **Không cột số nào có phân phối chuẩn** (D'Agostino-Pearson, mọi $p < 10^{-177}$).
  `capital_gain` và `capital_loss` có 92% và 95% giá trị bằng 0.
- **Các cột số gần như độc lập** với nhau ($|r|$ lớn nhất 0,15 theo Pearson, 0,17 theo
  Spearman). Chỗ trùng thông tin duy nhất là `education` ↔ `education_num` (ánh xạ 1-1),
  nên bỏ `education`.
- **Ô thiếu không phải MCAR** (Little's test tự cài: $d^2 = 1.235$, 28 bậc tự do,
  $p \approx 2{,}5 \cdot 10^{-242}$). Người thiếu `workclass`/`occupation` có tỉ lệ `>50K`
  chỉ 10%, so với 25% ở người khai đủ.

Nguồn: [chương 1](01_EDA_tabular.ipynb), mục 1.2–1.4.

### 1.1. Điền giá trị thiếu

Thí nghiệm: giấu ngẫu nhiên 10% ô ở 6 cột số (vốn đầy đủ), cho mỗi cách điền đoán lại,
lặp 5 lần. RMSE được chia cho độ lệch chuẩn của cột, nên **1 nghĩa là đoán tệ ngang
việc lấy trung bình**.

| Chiến lược | RMSE chuẩn hoá (TB 6 cột) | Thời gian (10.000 dòng) |
|---|---|---|
| MICE | 0,976 | 0,10 s |
| Mean | 0,986 | 0,01 s |
| Median | 0,994 | 0,01 s |
| k-NN, k = 10 | 1,037 | 2,9 s |
| Mode | 1,049 | 0,01 s |
| k-NN, k = 5 | 1,108 | 2,9 s |
| k-NN, k = 3 | 1,205 | 2,9 s |

Nguồn: [chương 2](02_preprocessing_tabular.ipynb), mục 2.2.

- **Không cách nào đoán tốt hơn hẳn trung bình.** MICE hơn Mean 0,01, nhỏ hơn độ dao
  động giữa 5 lần giấu (khoảng 0,025). Lý do nằm ở chương 1: các cột số gần như không
  tương quan, nên "hỏi các cột khác" không có gì để hỏi.
- **k-NN tệ hơn trung bình, và càng ít hàng xóm càng tệ.** Hàng xóm không thật sự giống
  ở cột bị thiếu, nên trung bình của 3 người dao động mạnh hơn trung bình của cả cột.
  Tăng $k$ thì k-NN tiến dần về Mean.
- **Ô thiếu thật nằm ở cột phân loại**, không đo RMSE được, và bảng trên không áp dụng
  cho chúng. Ở đây quyết định dựa vào chương 1: thiếu là **thông tin** (10% so với 25%
  `>50K`), nên gán thành nhóm riêng **"Unknown"** thay vì điền mode. Điền mode sẽ đẩy
  1.843 người không khai nghề vào nhóm `Prof-specialty`, một nhóm có thu nhập khác hẳn.

### 1.2. Chuẩn hoá

$W$ là thống kê Levene (bản trung vị): càng nhỏ thì các cột càng đồng đều về độ phân
tán. Mọi $p$ đều gần 0, nên chỉ so $W$.

| Cách | $W$ (6 cột) | $W$ (4 cột không capital) | \|độ xiên\| lớn nhất | Vấn đề |
|---|---|---|---|---|
| Chưa chuẩn hoá | 35.426 | 35.997 | 11,95 | độ lệch chuẩn chênh nhau khoảng 40.000 lần |
| Min-Max | 11.949 | 7.001 | 11,95 | vài giá trị cực lớn ép phần còn lại về sát 0 |
| Z-score | 4.069 | 530 | 11,95 | không đổi hình dạng phân phối |
| Robust | 672 | 5.199 | 11,95 | IQR của capital = 0, nên capital không được co giãn |
| Quantile (uniform) | 7.528 | 812 | 4,30 | |
| Quantile (normal) | 789 | **319** | 4,32 | 92% số 0 bị đẩy thành một "cục" ở −5,2 |
| **log1p (capital) + Z-score** | 3.037 | 530 | 4,31 | |

Nguồn: [chương 2](02_preprocessing_tabular.ipynb), mục 2.3.

- Ba cách "dời và co giãn" (Min-Max, Z, Robust) giữ nguyên độ xiên 11,95. Chỉ Quantile
  và log1p đổi được hình dạng.
- Quantile-normal có $W$ nhỏ nhất, tức "đồng đều" nhất theo kiểm định, nhưng bằng cách
  tạo ra điểm ảo. Đây là ví dụ một con số đẹp đi kèm một biểu diễn tệ.
- **Chọn log1p + Z-score**: giảm độ xiên ngang Quantile, mọi cột có độ lệch chuẩn 1,
  không tạo điểm ảo, đảo ngược được. Mô hình cây không cần bước này.

### 1.3. Ngoại lai

Năm phương pháp chạy trên cùng ma trận (log1p + Z-score). Cột KS là thống kê $D$ lớn
nhất qua 6 cột, so phân phối trước và sau khi bỏ ngoại lai.

| Phương pháp | Tỉ lệ ngoại lai | Tỉ lệ `>50K` trong ngoại lai | $D$ lớn nhất (KS) |
|---|---|---|---|
| IQR (từng cột) | 41,7% | 28% | 0,169 (`hours_per_week`) |
| Z-score (từng cột) | 14,1% | 55% | 0,065 |
| Isolation Forest, c = 0,05 | 5,0% (do ta đặt) | 55% | 0,025 |
| LOF, k = 20 | 3,0% | 16% | 0,006 |
| DBSCAN (eps chọn bằng điểm gãy tự cài) | 2,9% | 37% | 0,010 |
| *Toàn bộ dữ liệu* | | *24%* | |

Nguồn: [chương 2](02_preprocessing_tabular.ipynb), mục 2.4.

- **Tỉ lệ chênh nhau khoảng 14 lần** (2,9% tới 41,7%; không tính Isolation Forest vì
  tỉ lệ của nó do ta đặt). IQR đánh dấu gần nửa dân số, vì IQR của hai
  cột capital bằng 0 (ai có lãi vốn cũng thành ngoại lai) và `hours_per_week` dồn vào
  mốc 40 giờ (ngưỡng IQR chỉ 32,5–52,5 giờ). IQR giả định dữ liệu liên tục một đỉnh,
  không hợp với cột "đa số bằng 0" hay cột dồn vào số tròn.
- **Các phương pháp hầu như không đồng ý**: Jaccard cao nhất 0,34; LOF gần như tách biệt
  với tất cả (≤ 0,11); chỉ 122 dòng bị cả 5 đánh dấu. Mỗi phương pháp hỏi một câu khác:
  IQR/Z hỏi "có cột nào cực trị", Isolation Forest/DBSCAN hỏi "có xa đám đông chung",
  LOF hỏi "có thưa hơn hàng xóm gần".
- **Tham số quyết định "ai là ngoại lai"**: tỉ lệ của Isolation Forest chính là
  contamination ta đặt; LOF đổi $k$ từ 10 sang 50 vẫn khoảng 3% nhưng Jaccard giữa hai
  tập chỉ 0,135, tức gần như khác người.
- **Chọn giữ lại toàn bộ.** Không có giá trị vô lý (tuổi 17–90, giờ làm 1–99). Ngoại lai
  theo Z-score và Isolation Forest có 55% là `>50K`, gấp đôi mức chung. 159 người có
  `capital_gain` = 99.999 đều `>50K`: đây là chặn trần khi công bố số liệu, không phải
  lỗi. Xoá ngoại lai là xoá chính lớp thiểu số mô hình cần học.

### 1.4. Mã hoá biến phân loại

F1 là của hồi quy logistic, 5-fold CV, bộ mã hoá học lại trong từng fold.

| Cách | Số cột | Số cột VIF > 10 | F1 (TB ± SD) |
|---|---|---|---|
| **One-Hot bỏ 1 cột** | 85 | 8 | **0,649** ± 0,010 |
| One-Hot đủ cột | 92 | 86 | 0,648 ± 0,010 |
| Binary (`native_country`, tự cài) + One-Hot | 50 | 8 | 0,646 ± 0,010 |
| Target (cross-fitting 5 phần) | 13 | 2 | 0,634 ± 0,013 |
| Frequency | 13 | 0 | 0,592 ± 0,010 |
| Ordinal | 13 | 0 | 0,544 ± 0,007 |

Nguồn: [chương 2](02_preprocessing_tabular.ipynb), mục 2.5.

- **VIF thấp không có nghĩa là mã hoá tốt.** Ordinal và Frequency có VIF thấp nhất
  nhưng F1 thấp nhất: chúng nén mỗi biến về một cột nên mất thông tin (Ordinal còn tạo
  thứ tự giả theo bảng chữ cái).
- **VIF giúp tìm ra một chỗ trùng thông tin nằm sẵn trong dữ liệu**: dù đã bỏ một cột
  One-Hot, vẫn còn 3 cột VIF = ∞, vì `occupation` = Unknown xảy ra **khi và chỉ khi**
  `workclass` là Unknown hoặc Never-worked. Đây chính là nullity correlation 0,998 của
  chương 1, hiện ra dưới dạng khác.
- **Target Encoding tạo đa cộng tuyến mới**: `relationship` và `marital_status` cùng
  thành "tỉ lệ `>50K` của nhóm", VIF ≈ 18.
- **Rò rỉ nhãn**: trên 7 biến của Adult gần như không thấy (F1 chênh 0,0003), vì chỉ 1%
  số dòng thuộc nhóm dưới 30 người. Thí nghiệm cực đoan coi `fnlwgt` (21.648 giá trị)
  là biến phân loại: mã hoá rò rỉ cho F1 **0,785**, mã hoá đúng cho F1 **0**. Con số
  0,785 hoàn toàn là nhãn bị chép vào đặc trưng.
- **Chọn One-Hot bỏ giá trị phổ biến nhất.** Ba cách đầu chênh nhau dưới 0,003, nhỏ hơn
  độ lệch giữa các fold; chọn One-Hot vì mỗi hệ số có nghĩa rõ ("so với nhóm phổ biến
  nhất").

### 1.5. Lựa chọn và giảm chiều đặc trưng

Bốn cách xếp hạng 13 biến, sau đó lấy top-$k$ biến và đo F1 (hồi quy logistic, 5-fold
CV trên 80% huấn luyện). Mô hình đủ 13 biến đạt F1 0,645.

| Cách xếp hạng | 3 biến đầu | F1 với 3 biến | $k$ nhỏ nhất kém đủ biến ≤ 0,005 |
|---|---|---|---|
| Kiểm định (η, Cramér's V) | relationship, marital_status, occupation | 0,584 | 10 (F1 0,644) |
| Mutual Information | relationship, marital_status, capital_gain | 0,286 | 10 (0,642) |
| Random Forest importance | capital_gain, education_num, relationship | 0,602 | 10 (0,642) |
| Gradient Boosting importance | capital_gain, marital_status, education_num | 0,597 | 10 (0,644) |
| RFECV (hệ số hồi quy) | giữ 63 / 84 cột | — | F1 0,646 |
| PCA | 40 thành phần mới bắt kịp | — | 2 thành phần: 0,49 |

Nguồn: [chương 2](02_preprocessing_tabular.ipynb), mục 2.6.

- **Xếp hạng từng biến một mình không thấy được trùng thông tin.** MI đặt hai biến hôn
  nhân lên đầu, nhưng hai biến này gần như là một, nên 2 biến đầu cho F1 ≈ 0 và 3 biến
  đầu chỉ 0,286. Kiểm định và hai mô hình cây đạt khoảng 0,6 ngay ở $k = 3$ vì có một
  biến hôn nhân cùng một biến tách người giàu trong nhóm đã kết hôn.
- **Mỗi phương pháp có điểm mù riêng.** `capital_gain` hạng 7 theo ANOVA nhưng hạng 1
  theo cả hai mô hình cây, vì quan hệ của nó với nhãn là ngưỡng chứ không phải trung
  bình. `fnlwgt` không có ý nghĩa thống kê ($p = 0{,}20$), nhưng MI xếp hạng 9 và Random
  Forest hạng 10, do MI ước lượng cho biến liên tục lệch dương và Gini importance ưu ái
  biến nhiều giá trị.
- **Chọn biến tốt hơn giảm chiều** ở tập này. PCA không nhìn nhãn, giữ hướng có phương
  sai lớn (chủ yếu từ 6 cột số) chứ không giữ hướng có ích cho việc đoán thu nhập.
- **Chọn 10 biến** theo xếp hạng kiểm định: bỏ `race`, `native_country`, `fnlwgt`; số
  cột sau mã hoá giảm từ 84 xuống 39. Trên tập kiểm tra (dùng một lần): F1 **0,654**
  so với **0,656** của mô hình đủ biến.

### 1.6. Pipeline cuối cùng cho Adult

| Bước | Lựa chọn | Lý do chính |
|---|---|---|
| Cột trùng | Bỏ `education` | ánh xạ 1-1 với `education_num` |
| Ô thiếu (cột phân loại) | Nhóm "Unknown" | thiếu mang thông tin (10% so với 25% `>50K`) |
| Chuẩn hoá | log1p (capital) + Z-score | đổi được hình dạng mà không tạo điểm ảo |
| Ngoại lai | Giữ | người thật, phần lớn thuộc lớp `>50K` |
| Mã hoá | One-Hot bỏ giá trị phổ biến nhất | F1 cao nhất, hệ số dễ đọc |
| Chọn đặc trưng | 10 biến | F1 giữ nguyên, số cột giảm 54% |

## 2. Phần (b): dữ liệu văn bản IMDB

IMDB có 25.000 bài train và 25.000 bài test, nhãn khen/chê 50/50. Phần khám phá
([chương 6](06_text_preprocessing.ipynb), mục 6.1–6.4) cho các phát hiện dùng ở các
bước sau:

- **Độ dài không phân biệt khen với chê**: cùng trung vị 174 từ; Mann-Whitney U
  $p = 0{,}65$, rank-biserial −0,003. Mô hình phải dựa vào nội dung từ.
- **Văn bản thô bẩn**: 58,7% số bài có thẻ `<br />`, và mẩu `br` đứng hạng 7 trong mọi
  "từ" của train.
- **Từ vựng tuân theo Zipf** ở dải hạng 10–10.000 ($s = 1{,}11$, $R^2 = 0{,}997$):
  100 từ phổ biến nhất chiếm 51% số token, còn 38% số type chỉ xuất hiện đúng một lần.
  Đầu phân phối dự báo việc bỏ stop words sẽ làm văn bản ngắn đi nhiều; đuôi dài dự báo
  OOV và ma trận thưa.

### 2.1. Pipeline chuẩn hoá

Từ vựng đo bằng cách cắt theo khoảng trắng trên train, sau mỗi bước.

| Bước | Thay đổi từ vựng | Tỉ lệ bài bị sửa | Ghi chú |
|---|---|---|---|
| 1. Chữ thường | −10,3% | | gộp `The` vào `the` |
| 2. Bỏ HTML | −6,2% | 58,7% | khớp 58,66% bài có `<br />` ở 6.1 |
| 3. Bỏ URL | ≈ 0 | 0,37% | |
| 4. Bỏ mention, hashtag | ≈ 0 | 0,09% | dành cho văn bản mạng xã hội |
| 5. Bỏ ký tự đặc biệt và số | **−66,2%** | | `movie.`, `movie,`, `(movie` gộp làm một |
| 6. Chuẩn hoá khoảng trắng | 0 | | chỉ bớt khoảng 36 ký tự mỗi bài |
| **Cả pipeline** | **280.617 → 79.722 (−71,6%)** | | |

Nguồn: [chương 6](06_text_preprocessing.ipynb), mục 6.5.

- Tác động của từng bước **dự đoán được từ EDA**: 6.1 đếm được nhiều thẻ HTML và rất ít
  URL, và đúng là bước 2 có tác dụng, bước 3 gần như không.
- **Bước 5 làm mất một tín hiệu mạnh.** 5,9% số bài tự chấm điểm dạng `x/10`. Trong
  611 bài tự chấm 0–4 chỉ 0,8% là khen; trong 827 bài chấm trên 6 có 96,5% là khen, vì
  nhãn IMDB được tạo từ chính số sao người viết chấm. Bỏ mọi chữ số là bỏ gần như chính
  nhãn của 6% số bài. Ta vẫn giữ quy tắc vì chương này học từ ngôn từ, và ghi rõ đánh đổi.

### 2.2. Bốn chiến lược tokenization

Cả bốn chạy trên văn bản đã chuẩn hoá; từ vựng học từ train, OOV đo trên test.

| Chiến lược | Từ vựng | OOV theo token | OOV theo type | Token mỗi bài |
|---|---|---|---|---|
| Sentence (NLTK Punkt) | 308.389 | 94,1% | 98,5% | 12,8 |
| Word (NLTK) | 73.389 | 0,84% | 36,25% | 244,8 |
| Word, chỉ giữ từ gặp ≥ 5 lần | 28.761 | 1,90% | | 244,8 |
| **BPE tự cài** (8.000 phép gộp) | 8.022 | ≈ 0% | 0,15% | 276,8 |
| Character | 31 | 0% | 0% | 1.260,8 |

Nguồn: [chương 6](06_text_preprocessing.ipynb), mục 6.6.

- **Đánh đổi chung**: đơn vị càng lớn thì từ vựng càng lớn, chuỗi càng ngắn, OOV càng
  cao.
- **OOV theo type và theo token khác nhau hơn 40 lần** ở word-level (36% so với 0,84%): từ
  lạ có nhiều loại nhưng loại nào cũng hiếm. Đây là đuôi dài Zipf. Vì vậy cắt các từ gặp
  dưới 5 lần làm từ vựng giảm 61% mà OOV theo token chỉ tăng lên 1,9%.
- **Câu không dùng làm đơn vị từ vựng được**: 98,5% số câu ở test chưa từng gặp. Phần
  "trùng" còn lại chủ yếu là mảnh vụn pipeline tạo ra (`mr .`, `out of .`).
- **BPE là điểm cân bằng**: từ vựng bằng khoảng 1/9 word-level, OOV gần 0, chuỗi chỉ dài
  hơn 13%; 89,6% số lần xuất hiện của từ ở test vẫn là một token nguyên. Nhưng 10 từ OOV
  phổ biến nhất đều là tên riêng (*Ponyo*, *Chupacabra*), và BPE cắt chúng thành mảnh
  vô nghĩa (`ch|up|ac|ab|ra`). BPE giải quyết được việc **biểu diễn** từ lạ, không giải
  quyết được việc **hiểu** nó.
- **Chọn word-level cho BoW/TF-IDF** ở 6.9: OOV theo token dưới 1%, và từ OOV chủ yếu là
  tên riêng, không mang sắc thái khen chê.

### 2.3. Stop words, stemming và lemmatization

| Biến thể | Từ vựng | Token mỗi bài | Mô hình | Accuracy (5-fold) |
|---|---|---|---|---|
| Giữ stop words | 79.515 | 232,2 | Naive Bayes | 0,8450 |
| **Bỏ stop words** | 79.323 | 120,0 | Naive Bayes | **0,8601** (5/5 fold tốt hơn) |
| Bỏ stop words, giữ từ phủ định | | | Naive Bayes | 0,8588 |
| Không stemming | 79.515 dạng | | Logistic Regression | 0,8746 |
| Porter | 56.098 dạng (collision 44,6%) | | Logistic Regression | 0,8702 (0/5 fold tốt hơn) |
| Snowball | 49.291 dạng (collision 57,6%) | | Logistic Regression | 0,8709 (1/5) |
| WordNet (không gán từ loại) | 71.932 dạng (collision 19,0%) | | Logistic Regression | 0,8765 (4/5) |

Nguồn: [chương 6](06_text_preprocessing.ipynb), mục 6.7–6.8.

- **Bỏ stop words giúp Naive Bayes rõ rệt** (+1,5 điểm, cả 5 fold, gấp gần 5 lần độ dao
  động của chênh lệch), dù chỉ bớt 192 type: bài ngắn đi 48%. Nhưng MI cho thấy stop
  words **không** vô thông tin: MI trung bình của chúng gấp 6,9 lần từ thường, và `no`
  đứng hạng 12 trong mọi từ. Hai kết quả không mâu thuẫn: MI chấm từng từ một mình, còn
  Naive Bayes cộng hơn 100 "lá phiếu" stop words mỗi bài, các phiếu này đi cùng nhau
  (trái giả định độc lập) và lấn át vài phiếu mạnh như *bad*, *great*. Đây là giả
  thuyết, chưa kiểm trực tiếp.
- **Giữ từ phủ định không giúp gì** cho Naive Bayes trên từ đơn: `not` đứng một mình
  không biết đang phủ định từ nào. Tín hiệu này chỉ dùng được qua cặp từ (*not good*),
  tức TF-IDF với n ≥ 2 ở mục 2.4.
- **Stemming làm giảm nhẹ accuracy**: gộp đúng nhiều (`watched`, `watching` → `watch`)
  nhưng cũng trộn nghĩa (`general`/`generous`/`generic` → `gener`;
  `universe`/`university` → `univers`). Mọi chênh lệch ở nhóm này dưới 0,5 điểm, cùng cỡ
  độ lệch giữa các fold, nên kết luận chắc nhất là "stemming không giúp gì cho bài này".
  Với 25.000 bài, mô hình đủ ví dụ để học riêng từng dạng từ.

### 2.4. Vector hoá

Số chiều và độ thưa đo trên 25.000 bài train. Silhouette (theo nhãn thật, khoảng cách
$1 - \cos$) đo trên mẫu 2.000 bài. Linear SVM đo trên mẫu 5.000 bài, 5-fold.

| Biểu diễn | Số chiều | Sparsity | Silhouette (nhãn) | P(cặp cùng lớp giống hơn) | Linear SVM accuracy |
|---|---|---|---|---|---|
| BoW (n = 1) | 46.894 | 99,70% | +0,0082 | 0,511 | |
| TF-IDF (n = 1) | 46.894 | 99,70% | +0,0030 | 0,516 | |
| **TF-IDF (n ≤ 2)** | 432.058 | 99,93% | +0,0013 | 0,517 | **0,8788** |
| TF-IDF (n ≤ 3) | 919.088 | 99,95% | +0,0009 | 0,517 | |
| Word2Vec tự cài (trung bình vector từ) | 100 | 0% | +0,0761 | 0,569 | 0,8710 |
| Sentence Transformer (all-MiniLM-L6-v2) | 384 | 0% | +0,0161 | | 0,8060 |

Nguồn: [chương 6](06_text_preprocessing.ipynb), mục 6.9–6.10. Silhouette của Sentence
Transformer đo trên mẫu 5.000 bài ở 6.10; Word2Vec và TF-IDF đo lại trên mẫu đó cho số
gần như cũ (+0,0748 và +0,0012).

- **Silhouette của mọi biểu diễn gần 0**: hai lớp khen và chê chồng lên nhau, không tạo
  thành hai cụm. K-Means k = 2 cũng không tìm ra khen/chê (ARI cao nhất 0,13, của
  Word2Vec).
- **Nhưng bộ phân loại tuyến tính vẫn đạt khoảng 87–88%.** Mục 3.2 giải thích vì sao hai
  thước đo này không mâu thuẫn.
- **Thêm n-gram làm không gian thưa hơn**: số chiều gấp 9 lần (n ≤ 2) và 20 lần (n ≤ 3),
  mỗi bài chỉ có khoảng 140–420 ô khác 0, nên hai bài bất kỳ gần như không có chiều chung và
  silhouette giảm dần.
- **Word2Vec tự cài học được nghĩa của từ** (*boring* → *dull* 0,81; *excellent* →
  *outstanding* 0,81), 100 chiều mà SVM chỉ kém TF-IDF 0,78 điểm, trong khi độ lệch của
  chênh lệch giữa các fold là 1,69 điểm, nên chưa đủ bằng chứng nói cái nào hơn. Điểm
  yếu: từ trái nghĩa nằm gần nhau (*good* và *bad*: 0,69), vì chúng đứng ở cùng vị trí
  trong câu.
- **Sentence Transformer thua TF-IDF 7,28 điểm ở cả 5 fold**, dù hiểu "cùng nghĩa" tốt
  hơn hẳn (*masterpiece* / *gem of a film*: 0,600 so với 0,007 của TF-IDF). Ba lý do:
  40,8% số bài dài hơn 256 token nên bị cắt mất phần cuối; mô hình được huấn luyện để câu
  cùng nghĩa ở gần nhau chứ không để tách khen/chê ("The film was good" và "…not good at
  all" có cosine 0,711); cả bài bị nén vào 384 số trong khi TF-IDF giữ riêng từng cặp từ
  như *not good*, *waste of*.

## 3. Thảo luận: mình học được gì sau khi làm xong?

### 3.1. "Có khác biệt" chưa chắc đã là "khác biệt lớn" (chuyện cái kính lúp)

Khi soi một đám đông rất lớn (Adult có 32.561 người, IMDB có 25.000 bài), chỉ cần nhóm
này cao hơn nhóm kia 1 milimet thôi là máy đo thống kê (p-value) cũng la lên: "Hai nhóm
này khác nhau rõ rệt nha!".

Bài học: đừng chỉ nghe tiếng chuông báo động (p-value nhỏ) rồi hoảng. Phải lấy thước ra
đo xem khoảng cách đó thật sự dài bao nhiêu (**độ lớn hiệu ứng**). Ví dụ: người thiếu và
không thiếu `native_country` có tuổi trung bình 38,7 và 38,6. Máy báo "khác nhau"
($p = 5 \cdot 10^{-6}$), nhưng ngoài đời thì coi như bằng nhau.

| Chỗ | p-value | Độ lớn hiệu ứng | Đọc đúng |
|---|---|---|---|
| D'Agostino-Pearson, 6 cột số Adult | mọi $p < 10^{-177}$ | độ xiên 0,23 tới 11,95 | `hours_per_week` (0,23) gần đối xứng, capital (11,95) lệch cực mạnh, dù cùng "không chuẩn" |
| MCAR của `native_country` | $5 \cdot 10^{-6}$ | tuổi TB 38,7 so với 38,6; `>50K` 25% so với 24% | MAR yếu, cách điền ít ảnh hưởng |
| TTR từng bài, khen so với chê | $1{,}9 \cdot 10^{-7}$ | rank-biserial −0,04 | không đáng kể; đổi cách tính là đổi chiều |
| Cosine cặp cùng lớp so với khác lớp (TF-IDF n ≤ 2) | $\approx 4 \cdot 10^{-9}$ | P(cùng > khác) = 0,52 | gần như đoán mò (0,50) |

Vì vậy, ở mọi kiểm định mình đều báo kèm một con số đo độ lớn (độ xiên, Cramér's V,
rank-biserial, P(bên này lớn hơn bên kia), thống kê $W$, $D$). Máy cũng không phải lúc
nào cũng la: độ dài bài khen và bài chê cho $p = 0{,}65$ với cùng cỡ mẫu, nên ở đó "không
khác nhau" là thật chứ không phải do thiếu dữ liệu.

Thêm một lưu ý: nhiều phép kiểm ở đây không thoả giả định "các mẫu độc lập" (mẫu "sau khi
bỏ ngoại lai" vốn là một phần của mẫu "trước"; các cặp cosine dùng chung bài; các fold
dùng chung dữ liệu). Khi đó p-value còn lạc quan hơn nữa, nên mình đọc độ lớn thay vì
$p$, hoặc dùng p-value hoán vị như ở Little's test.

### 3.2. Mỗi cái thước đo một thứ khác nhau

Có lúc hai chỉ số cho hai kết quả nghe như cãi nhau, nhưng thật ra là vì chúng đang hỏi
hai câu khác nhau.

Ví dụ rõ nhất: đưa hai bài review **cùng một phim kinh dị** (một bài khen, một bài chê)
cho hai cái máy.

- **Máy 1 (silhouette)** nhìn toàn bộ từ trong bài và hỏi: "Hai bài này có giống nhau
  không?". Nó bảo: "Giống! Cả hai đều nói về ma quỷ, máu me, cùng tên diễn viên." Vì phần
  lớn từ trong bài nói về **chủ đề** chứ không nói về khen/chê, các bài không tự tách
  thành hai đám Khen và Chê: silhouette chỉ +0,0013 (TF-IDF n ≤ 2), gần như bằng 0.
- **Máy 2 (Linear SVM)** chỉ cần tìm đúng mấy chục từ cảm xúc như *great*, *worst*,
  *waste* và cho chúng trọng số lớn. Nhờ vậy nó vẫn đoán đúng Khen/Chê 87,9% số bài.

Hai máy không mâu thuẫn: silhouette thấp không có nghĩa là cách biểu diễn vô dụng, nó chỉ
nói khen/chê không phải "cấu trúc chính" của dữ liệu. Bảng dưới là các cặp khác cũng vậy:

| Thước đo A | Thước đo B | A hỏi | B hỏi |
|---|---|---|---|
| Silhouette ≈ 0 | SVM accuracy ≈ 88% | trên **mọi chiều**, hai lớp có tách thành hai cụm không | có **một hướng** nào tách được hai lớp không |
| MI: stop words có ích | Naive Bayes: bỏ stop words tốt hơn | từng từ một mình nói gì về nhãn | các từ cộng chung trong một mô hình thì sao |
| VIF thấp (Ordinal) | F1 thấp nhất (Ordinal) | các cột có chồng lên nhau không | các cột còn giữ thông tin có ích không |
| Levene: Quantile-normal đồng đều nhất | Violin plot: Quantile tạo điểm ảo | độ phân tán điển hình có bằng nhau không | dữ liệu sau biến đổi có hợp lý không |
| RMSE: MICE tốt nhất | Chương 1: ô thiếu thật là MAR | đoán lại ô giấu ngẫu nhiên tốt tới đâu | ô thiếu thật có giống ô giấu ngẫu nhiên không |

Bài học: muốn biết một cách tiền xử lý tốt hay không, hãy nhìn thước đo của **mục tiêu
cuối cùng** (đoán đúng Khen/Chê, hay đúng thu nhập `>50K`, tức F1 hoặc accuracy). Các
thước đo phụ (silhouette, VIF, Levene, RMSE trên ô giấu) chỉ để hiểu bên trong dữ liệu
đang có chuyện gì.

### 3.3. Dọn dẹp quá tay là vứt nhầm luôn manh mối

Nhiều người nghĩ "làm sạch dữ liệu" là phải xoá hết ô trống, xoá hết số lạ. Làm vậy chẳng
khác gì quét nhà rồi hốt luôn cái chìa khoá đem đổ rác.

- **Ô trống ở Adult:** người bỏ trống nghề nghiệp ít khi có thu nhập cao (chỉ 10% là
  `>50K`, so với 25% ở người có khai). Nếu điền bừa nghề phổ biến nhất cho "sạch bảng",
  mình xoá mất dấu hiệu nhận ra nhóm người này.
- **Ngoại lai ở Adult:** những người bị máy coi là "kỳ dị" (nhiều người có lãi đầu tư
  rất cao) thật ra là người thật, và 55% trong số họ có thu nhập `>50K`, gấp đôi mức
  chung 24%. Xoá họ là xoá đúng nhóm mô hình cần tìm.
- **Chữ số ở IMDB:** xoá hết số cho "gọn" thì xoá luôn điểm người viết tự chấm như `2/10`
  hay `9/10`, thứ gần như nói thẳng đáp án (chấm 0–4 thì chỉ 0,8% là bài khen, chấm trên
  6 thì 96,5%).

| Bước "làm sạch" | Tín hiệu bị xoá | Bằng chứng |
|---|---|---|
| Điền mode cho ô thiếu | "người này không khai nghề" | `>50K` 10% khi thiếu, 25% khi đủ |
| Xoá ngoại lai | người thu nhập cao | 55% ngoại lai (Z, Isolation Forest) là `>50K`, so với 24% |
| Bỏ mọi chữ số | điểm tự chấm `x/10` | 0,8% khen khi chấm 0–4, 96,5% khi chấm trên 6 |
| Bỏ stop words | từ phủ định | `no` hạng 12 theo MI trong mọi từ |
| Stemming | phân biệt *generous* (khen) với *generic* (chê) | cùng gốc `gener`; Porter kém gốc ở cả 5 fold |

Nhưng cũng có bước làm sạch giúp thật: bỏ HTML xoá được mẩu rác `br` (đứng hạng 7 trong
các từ phổ biến); bỏ stop words tăng Naive Bayes 1,5 điểm. Nên mình không coi bước nào là
"mặc định đúng": bước nào cũng được đo trước và sau rồi mới quyết định giữ hay bỏ.

Bài học: trước khi bấm nút xoá hay gộp một nhóm dữ liệu, phải tự hỏi: "Nhóm sắp bị xoá
này có gì khác phần còn lại không?".

### 3.4. Đồ đơn giản thường chạy ngon hơn đồ tối tân

Trong bài này, những cách nghe rất "ngầu" và phức tạp (MICE, PCA, Sentence Transformer)
lại thua hoặc chỉ ngang những cách rất cơ bản (điền trung bình, giữ lại 10 cột tốt nhất,
đếm từ bằng TF-IDF).

| Bước | Cách đơn giản | Cách phức tạp | Kết quả |
|---|---|---|---|
| Điền khuyết | Mean | MICE, k-NN | Mean ngang MICE (chênh 0,01 < dao động 0,025), hơn k-NN |
| Mã hoá | One-Hot | Target Encoding | 0,649 so với 0,634 |
| Giảm số cột | Chọn 10 biến | PCA | PCA cần khoảng 40 thành phần mới bằng |
| Chuẩn hoá từ | Không làm gì | Porter, Snowball | Không làm gì 0,8746, Porter 0,8702 |
| Vector hoá | TF-IDF n ≤ 2 | Sentence Transformer | 0,8788 so với 0,8060 |

Tại sao vậy? Không phải vì đồ xịn bị hỏng, mà vì nó không hợp với dữ liệu này. Giống như
lái siêu xe vào đường ruộng: siêu xe được làm cho đường nhựa, còn đường ruộng thì xe đạp
địa hình đơn giản lại chạy ngon hơn.

- **MICE và k-NN** đoán ô trống dựa vào các cột khác, nên cần các cột liên quan với nhau.
  Các cột số của Adult gần như không liên quan, nên chúng không hơn được điền trung bình.
- **PCA** giữ những hướng dữ liệu thay đổi nhiều nhất, nhưng hướng thay đổi nhiều nhất
  chưa chắc là hướng giúp đoán thu nhập.
- **Sentence Transformer** được học để tìm "hai câu cùng nghĩa", nên với nó câu "The film
  was good" và "…not good at all" khá giống nhau (độ giống 0,71, còn TF-IDF chỉ 0,33).
  Bài toán ở đây lại cần tách khen với chê.

Bài học: cách nào tốt là do giả định của nó có khớp dữ liệu hay không, và chỉ biết được
bằng cách so sánh có kiểm soát như trong book, chứ không phải cứ chọn cách mới hơn.

### 3.5. Dữ liệu bảng và văn bản tưởng khác nhau mà lại giống nhau

Một bên là bảng thông tin người dân, một bên là hàng chục nghìn bài review phim. Nhìn bề
ngoài chẳng liên quan gì, nhưng bên trong mắc chung một "căn bệnh" gọi là **đuôi dài**:

- **Ở Adult:** 92% số người có lãi đầu tư (`capital_gain`) bằng 0, chỉ lác đác vài người
  có số tiền rất lớn (tới 99.999), kéo đuôi dài tít ra phía sau.
- **Ở IMDB:** chỉ 100 từ quen thuộc (*the*, *is*, *movie*…) đã chiếm 51% số chữ, còn 38%
  số từ khác nhau chỉ xuất hiện đúng 1 lần.

| | Adult (bảng) | IMDB (văn bản) |
|---|---|---|
| Đơn vị | 1 người, 13 thuộc tính | 1 bài, độ dài thay đổi (trung vị 174 từ) |
| Số cột sau tiền xử lý | 39 (10 biến, One-Hot) | 46.894 tới 919.088 (BoW/TF-IDF), hoặc 100–384 (vector dày) |
| Độ thưa | thấp (phần lớn ô khác 0) | 99,7–99,95% (BoW/TF-IDF) |
| Phân phối lệch | `capital_gain`: 92% bằng 0, đuôi tới 99.999 | Zipf: 100 từ chiếm 51% token, 38% type xuất hiện 1 lần |
| Ô thiếu / OOV | 3 cột thiếu, không MCAR | 36% type ở test chưa gặp ở train, chủ yếu tên riêng |
| Thông tin bị xoá nếu làm sạch mạnh tay | ô thiếu, ngoại lai | chữ số, từ phủ định |
| Hiệu năng cuối | F1 0,654 (lớp `>50K`, mất cân bằng 76/24) | accuracy khoảng 0,88 (cân bằng 50/50) |

Cái đuôi dài gây hại ở cả hai nơi: ở Adult nó làm hỏng IQR, Robust Scaling và Min-Max; ở
IMDB nó tạo ra từ lạ (OOV) và ma trận gần như toàn số 0. Cách trị cũng giống nhau: đừng
chặt bỏ cái đuôi (vì sẽ mất thông tin) mà hãy **nén** nó lại: dùng `log1p` để thu nhỏ
các số khổng lồ ở Adult, còn ở IMDB thì bỏ bớt từ quá hiếm hoặc cắt chúng thành mảnh nhỏ
bằng BPE.

### 3.6. Tự chế đồ chơi thì phải kiểm tra xem nó chạy thật không

Đề chỉ cho dùng các thư viện trong danh sách, và thầy xác nhận (01/12/2026) phương pháp
nào không có sẵn trong đó thì tự viết lại. Vì vậy mình tự viết 6 phần (như bộ tách từ
BPE, Word2Vec…). Riêng BPE, sau đó thầy cho biết (04/12/2026) được dùng thư viện
`tokenizers` của Hugging Face, nhưng tự cài cũng được; mình giữ bản tự cài vì nó cho
thấy rõ từng bước gộp. Tự viết thì rất dễ sai ngầm, nên phần nào làm xong cũng có một phép kiểm
tra:

| Phần tự cài | Thay cho | Cách kiểm chứng | Kết quả |
|---|---|---|---|
| Little's MCAR test (numpy/scipy) | không thư viện nào có | xáo nhãn nhóm 500 lần: dữ liệu chắc chắn MCAR, phải bác bỏ khoảng 5% | 7,2%; bỏ hai nhóm nhỏ (7 và 27 dòng) thì 4,2%. p-value hoán vị 1/501 |
| Tìm điểm gãy k-distance cho DBSCAN | `kneed` | so với hình k-distance plot | gãy ở điểm 30.582 / 32.561, đúng chỗ đường cong vọt lên |
| Binary Encoding | `category_encoders` | ví dụ 5 giá trị và giá trị chưa gặp | mã đúng nhị phân, giá trị lạ → 000 |
| Word cloud (matplotlib) | `wordcloud` | đếm số từ đặt được | 100 / 100 từ mỗi lớp, không chồng chữ |
| BPE (Python thuần) | `tokenizers` | xem các phép gộp và cách tách | gộp đầu tiên `th`, `the</w>`, `ing</w>`; `over|acting`, `re|watched`; OOV ≈ 0 |
| Word2Vec skip-gram (PyTorch) | `gensim` | loss qua các vòng, láng giềng gần nhất | loss 2,648 → 2,462; *boring* → *dull*, *excellent* → *outstanding* |

Nhờ kiểm tra mà mình bắt được một lỗi nặng ở bản Word2Vec đầu tiên: nó dồn mọi từ về
cùng một hướng (từ nào cũng giống từ nào, độ giống khoảng 0,98 ở bản thử đó; bản thử này không giữ
lại trong notebook), vì các từ phổ biến bị
đẩy một bước quá lớn. Sửa lại cách tính (lấy trung bình loss và dùng Adam) thì nó mới
hiểu được *boring* (chán) gần nghĩa với *dull* (tẻ nhạt). Little's test cũng vậy: lần
kiểm đầu cho tỉ lệ bác bỏ nhầm 7,2% thay vì 5%; kiểm thêm thì thấy nguyên nhân là hai
nhóm quá nhỏ chứ không phải công thức sai.

## 4. Giới hạn: những chỗ mình làm chưa hoàn hảo

Không có phân tích nào hoàn hảo. Đây là những điểm người đọc nên biết để đánh giá đúng
kết quả:

1. **Bài thử điền ô trống dễ hơn thực tế.** Để xem cách nào đoán ô trống giỏi nhất, mình
   che ngẫu nhiên một số ô số (MCAR). Nhưng ô trống thật của Adult không trống ngẫu
   nhiên mà có lý do. Nên điểm RMSE chỉ cho biết khả năng đoán trong điều kiện lý tưởng.
2. **Có chỗ là suy luận chứ chưa có máy đo chứng minh.** Little's test chỉ khẳng định
   được "ô trống không phải ngẫu nhiên". Còn "vì sao họ bỏ trống" (MAR, có một phần
   MNAR ở `workclass`/`occupation`) là mình suy luận từ bối cảnh, dữ liệu không tự nói
   ra được.
3. **Điểm thử ở bước chọn đặc trưng hơi "đẹp" hơn thật một chút.** Mình dùng chung phần
   huấn luyện để vừa xếp hạng các cột vừa đo F1, nên F1 lúc đó hơi lạc quan. May là sai
   lệch này như nhau cho mọi phương pháp, và khi chấm thật một lần trên tập kiểm tra thì
   F1 (0,654) vẫn sát với lúc thử.
4. **WordNet lemmatizer hơi ngây thơ.** Vì không gắn nhãn từ loại (danh từ, động từ…)
   trước, nó coi mọi từ là danh từ: `watching` giữ nguyên, còn `was` bị cắt thành `wa`
   vô nghĩa. Kết quả gần với "chỉ bỏ chữ s số nhiều" hơn là đưa từ về dạng gốc thật.
5. **So sánh hơi thiệt cho Sentence Transformer.** Mình dùng nguyên mô hình, không dạy
   thêm về phim ảnh, chỉ chạy trên mẫu 5.000 bài (vì mã hoá trên CPU), và mô hình chỉ đọc
   được 256 token đầu nên 40,8% số bài bị mất đoạn cuối, chỗ người viết hay chốt "hay"
   hay "dở". Nếu chia bài thành đoạn hoặc dạy thêm, khoảng cách với TF-IDF **có thể** thu
   hẹp.
6. **Word2Vec được "nhìn trước" phần kiểm tra một chút.** Nó học trên toàn bộ tập train,
   gồm cả các bài sau đó dùng để kiểm tra chéo SVM. Nó không biết đáp án Khen/Chê (không
   dùng nhãn), nhưng vẫn là lợi thế nhỏ so với TF-IDF, vốn được học lại trong từng fold.
   Word2Vec cũng mới học 3 vòng, loss chưa dừng hẳn.
7. **Một vài lời giải thích mới là giả thuyết**, hợp lý nhưng chưa chạy thí nghiệm riêng
   để chứng minh: vì sao bỏ stop words (*the*, *is*, *a*…) giúp Naive Bayes; vì sao
   Word2Vec có silhouette cao nhất; vì sao từ lạ chủ yếu là tên riêng (mới xem 10 từ lạ
   phổ biến nhất).
8. **Những phần chưa làm:** UMAP (không có trong thư viện được phép; đề chỉ yêu cầu khi
   dữ liệu lớn, và PCA + t-SNE đã đủ để vẽ), và các kỹ thuật cân bằng lại nhóm `>50K` /
   `<=50K` (SMOTE/ADASYN/RUS, mục nâng cao).
9. **Bộ IMDB gốc bị trùng nhẹ:** 123 bài review có mặt ở cả train và test (0,5% tập
   test). Mình giữ nguyên để so được với các nghiên cứu khác, nhưng điều này làm tỉ lệ từ
   lạ (OOV) đo được thấp hơn thực tế một chút.

## 5. Tái sản xuất kết quả

- **Dữ liệu ghim phiên bản**: Adult ghim theo commit của repo Hugging Face và kiểm
  SHA-256; IMDB ghim theo commit (`stanfordnlp/imdb`) và kiểm số dòng; mô hình
  `all-MiniLM-L6-v2` cũng ghim theo commit. Xem `book/data_utils.py`.
- **Thư viện ghim phiên bản** trong `requirements.txt` (ví dụ scikit-learn 1.9.1, nltk
  3.10.4, torch 2.15.0, sentence-transformers 6.3.0).
- **Hạt giống ngẫu nhiên cố định** (`SEED = 42`) cho mọi bước có ngẫu nhiên: lấy mẫu,
  giấu ô thiếu, chia fold, Isolation Forest, t-SNE, Word2Vec.
- **Notebook được chạy từ đầu đến cuối trước khi commit**, kết quả lưu sẵn trong file;
  lúc build book không chạy lại (`execute_notebooks: off`). Cách chạy lại toàn bộ ghi ở
  README.
