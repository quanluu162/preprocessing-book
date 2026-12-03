"""Tải dữ liệu từ Hugging Face.

Các notebook trong book/ import file này. Dữ liệu thô được lưu vào data/raw/
(đã bỏ khỏi git). Mỗi bộ dữ liệu được ghim theo commit của repo trên Hugging Face,
để lần chạy nào cũng dùng đúng một bản dữ liệu.

- Adult: một file CSV, tải thẳng bằng urllib và kiểm SHA-256.
- IMDB: tải bằng thư viện `datasets` của Hugging Face (thư viện được đề bài cho phép).
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

# Thư mục gốc của repo: file này nằm ở <repo>/book/data_utils.py
REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"

_HF = "https://huggingface.co/datasets"

# tên -> (đường dẫn tương đối trong data/raw, URL ghim theo commit, SHA-256)
DATASETS = {
    "adult": (
        "adult/adult.csv",
        f"{_HF}/scikit-learn/adult-census-income/resolve/"
        "fbeef6ec0e6fd88a5028b94683144000a6b380d5/adult.csv",
        "250e154ed75714ae57a564926d66c6319cd6aac1bcd32774cc76841a88d74e53",
    ),
}

# IMDB: tên repo và commit trên Hugging Face, cùng số dòng mong đợi của mỗi phần
IMDB_REPO = "stanfordnlp/imdb"
IMDB_REVISION = "e6281661ce1c48d982bc483cf8a173c1bbeb5d31"
IMDB_ROWS = {"train": 25_000, "test": 25_000}


ADULT_NUMERIC = ["age", "fnlwgt", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
ADULT_CATEGORICAL = [
    "workclass", "education", "marital_status", "occupation",
    "relationship", "race", "sex", "native_country",
]
ADULT_TARGET = "income"


def load_adult():
    """Đọc tập Adult thành DataFrame.

    - Ô ghi "?" trong file gốc là ô thiếu, nên được đổi thành NaN.
    - Tên cột đổi dấu chấm thành gạch dưới (education.num -> education_num) cho dễ gõ.
    """
    import pandas as pd

    df = pd.read_csv(fetch("adult"), na_values="?")
    df.columns = [c.replace(".", "_") for c in df.columns]
    return df


def load_imdb():
    """Đọc tập IMDB, trả về hai DataFrame (train, test), mỗi cái có cột `text` và `label`.

    - `label`: 0 là chê, 1 là khen.
    - Lần đầu chạy sẽ tải về data/raw/imdb/; các lần sau đọc lại từ đó.
    - Báo lỗi nếu số dòng khác 25.000, để không vô tình phân tích sai bản dữ liệu.
    """
    from datasets import load_dataset

    # Chỉ lấy train và test; bỏ phần "unsupervised" (50.000 bài không nhãn) vì không dùng
    ds = load_dataset(
        IMDB_REPO,
        revision=IMDB_REVISION,
        data_files={s: f"plain_text/{s}-00000-of-00001.parquet" for s in IMDB_ROWS},
        cache_dir=str(RAW_DIR / "imdb"),
    )
    out = []
    for split, n in IMDB_ROWS.items():
        df = ds[split].to_pandas()
        if len(df) != n:
            raise ValueError(f"IMDB {split} có {len(df)} dòng, khác {n} dòng mong đợi.")
        out.append(df)
    return out[0], out[1]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name: str) -> Path:
    """Trả về đường dẫn file của bộ dữ liệu `name`; tải về nếu chưa có.

    Báo lỗi nếu SHA-256 không khớp, để không vô tình phân tích sai bản dữ liệu.
    """
    rel, url, expected = DATASETS[name]
    path = RAW_DIR / rel
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
    actual = _sha256(path)
    if actual != expected:
        raise ValueError(
            f"SHA-256 của {path} là {actual}, khác bản mong đợi {expected}. "
            "Xoá file này rồi chạy lại để tải bản đúng."
        )
    return path


# Mô hình Sentence Transformer dùng ở mục 6.10, ghim đúng một commit trên Hugging Face
ST_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
ST_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def load_sentence_model():
    """Tải mô hình all-MiniLM-L6-v2 (khoảng 90 MB) vào data/raw/models/, chạy trên CPU."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(ST_MODEL, revision=ST_REVISION, device="cpu",
                               cache_folder=str(RAW_DIR / "models"))
