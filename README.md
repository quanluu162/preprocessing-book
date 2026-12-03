# Tiền xử lý dữ liệu — Đồ án cá nhân CSC14004

- **Sinh viên:** Lưu Minh Quân — MSSV **24127223**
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

Đề bài chỉ cho dùng các thư viện có trong danh sách của đề. Vì vậy `requirements.txt`
không ghi `pyarrow`: thư viện này chỉ được `datasets` tự cài kèm để đọc file parquet.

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
└── 01_EDA_tabular.ipynb      Chương 1: EDA dữ liệu bảng
data/raw/                     dữ liệu tải về (bỏ qua trong git)
```

## Tài nguyên ngoài

- Little, R. J. A. (1988). *A Test of Missing Completely at Random for Multivariate Data
  with Missing Values.* JASA 83(404), 1198–1202. Dùng để cài Little's MCAR test.
