"""Tải dữ liệu từ Hugging Face và kiểm tra SHA-256.

Các notebook trong book/ import file này. Dữ liệu thô được lưu vào data/raw/
(đã bỏ khỏi git). Mỗi file được ghim theo commit của repo trên Hugging Face
và kiểm SHA-256, để lần chạy nào cũng dùng đúng một bản dữ liệu.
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
    "imdb_train": (
        "imdb/train.parquet",
        f"{_HF}/stanfordnlp/imdb/resolve/e6281661ce1c48d982bc483cf8a173c1bbeb5d31/"
        "plain_text/train-00000-of-00001.parquet",
        "db47d16b5c297cc0dd625e519c81319c24c9149e70e8496de5475f6fa928342c",
    ),
    "imdb_test": (
        "imdb/test.parquet",
        f"{_HF}/stanfordnlp/imdb/resolve/e6281661ce1c48d982bc483cf8a173c1bbeb5d31/"
        "plain_text/test-00000-of-00001.parquet",
        "b52e26e2f872d282ffac460bf9770b25ac6f102cda0e6ca7158df98c94e8b3da",
    ),
}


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
