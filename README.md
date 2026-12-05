# Tiền xử lý dữ liệu — Đồ án cá nhân CSC14004

- **Trường:** Khoa Công nghệ Thông tin, Trường Đại học Khoa học Tự nhiên, Đại học Quốc gia Thành phố Hồ Chí Minh
- **Môn:** Khai thác dữ liệu và ứng dụng (CSC14004)
- **Họ tên sinh viên:** Lưu Minh Quân
- **Mã số sinh viên:** 24127223
- **Book đã xuất bản:** https://quanluu162.github.io/preprocessing-book/
- **Đề bài:** https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/preprocessing/

## Dữ liệu

| Phần | Tập dữ liệu | Nguồn (công khai) | Kích thước |
|---|---|---|---|
| (a) Bảng | Adult Census Income | [Hugging Face `scikit-learn/adult-census-income`](https://huggingface.co/datasets/scikit-learn/adult-census-income) | 32.561 dòng × 15 cột; ô thiếu ghi bằng `?` ở `workclass` (5,64%), `occupation` (5,66%), `native.country` (1,79%) |
| (b) Văn bản | IMDB 50K Movie Reviews | [Hugging Face `stanfordnlp/imdb`](https://huggingface.co/datasets/stanfordnlp/imdb) | 25.000 bài train + 25.000 bài test, nhãn khen/chê 50/50 |

Dữ liệu thô không nằm trong repo. Notebook gọi `book/data_utils.py`, file này tự tải dữ
liệu về `data/raw/`. Mỗi bộ dữ liệu được ghim theo commit trên Hugging Face. Adult được
kiểm SHA-256. IMDB được tải bằng thư viện `datasets` của Hugging Face và được kiểm số dòng.

Đề bài chỉ cho dùng các thư viện có trong danh sách của đề. Giảng viên đã xác nhận
(04/12/2026) các thư viện được cài kèm theo chúng (dependency) cũng được phép. Code chỉ
import thư viện trong danh sách; `requirements.txt` ghim thêm vài thư viện cài kèm
(`pyarrow` để `datasets` đọc file parquet; `transformers`, `tokenizers`,
`huggingface_hub`, `safetensors` cho mô hình ở mục 6.10) để kết quả tái sản xuất được.

Mục 6.10 dùng mô hình học sẵn [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) qua thư viện
`sentence-transformers` (chạy trên PyTorch): đề nêu đích danh mô hình này, và giảng viên đã
xác nhận (03/12/2026) được dùng thư viện của Hugging Face. Mô hình (khoảng 90 MB) được
`book/data_utils.py` tải về `data/raw/models/`, ghim theo commit trên Hugging Face.
Word2Vec ở mục 6.9 thì tự cài bằng PyTorch, vì `gensim` không có trong danh sách.

## Cài đặt và build

Cần Python 3.13.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Chạy lại toàn bộ notebook (kết quả ghi đè vào file `.ipynb`):

```bash
cd book
jupyter nbconvert --to notebook --execute --inplace *.ipynb
```

Build book:

```bash
jupyter-book build book
# Mở book/_build/html/index.html
```

Lúc build, book không chạy lại notebook (`execute_notebooks: "off"` trong `book/_config.yml`),
mà dùng kết quả đã lưu sẵn trong các file `.ipynb`.

## Cấu trúc

```
book/
├── _config.yml, _toc.yml     cấu hình Jupyter Book
├── index.md                  trang mở đầu
├── data_utils.py             tải + kiểm tra dữ liệu, dùng chung cho các notebook
├── 01_EDA_tabular.ipynb      Chương 1: EDA dữ liệu bảng (Adult)
├── 02_preprocessing_tabular.ipynb
│                             Chương 2: điền khuyết, chuẩn hoá, ngoại lai, mã hoá,
│                             chọn đặc trưng (Adult)
├── 06_text_preprocessing.ipynb
│                             Chương 6: EDA văn bản, chuẩn hoá, tokenization, stop words,
│                             stemming, vector hoá (IMDB)
└── report.md                 Báo cáo: so sánh các kỹ thuật và thảo luận
data/raw/                     dữ liệu tải về (bỏ qua trong git)
requirements.txt              phiên bản cụ thể của mọi thư viện
```

## Tài nguyên ngoài

Dữ liệu:

- Becker, B., & Kohavi, R. (1996). *Adult.* UCI Machine Learning Repository.
  https://doi.org/10.24432/C5XW20
- Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011).
  *Learning Word Vectors for Sentiment Analysis.* ACL 2011, 142–150. Nguồn của tập IMDB.

Phương pháp:

- Little, R. J. A. (1988). *A Test of Missing Completely at Random for Multivariate Data
  with Missing Values.* JASA 83(404), 1198–1202. Dùng để cài Little's MCAR test.
- Porter, M. F. (1980). *An Algorithm for Suffix Stripping.* Program 14(3), 130–137.
- Sennrich, R., Haddow, B., & Birch, A. (2016). *Neural Machine Translation of Rare Words
  with Subword Units.* ACL 2016, 1715–1725. Dùng để cài BPE.
- Mikolov, T., Sutskever, I., Chen, K., Corrado, G., & Dean, J. (2013). *Distributed
  Representations of Words and Phrases and their Compositionality.* NeurIPS 2013. Dùng để
  cài Word2Vec skip-gram với negative sampling.
- Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese
  BERT-Networks.* EMNLP-IJCNLP 2019, 3982–3992.
- Clauset, A., Shalizi, C. R., & Newman, M. E. J. (2009). *Power-Law Distributions in
  Empirical Data.* SIAM Review 51(4), 661–703. Nhắc tới ở phần phê bình Zipf.
