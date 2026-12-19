"""Biến văn bản thành vector bằng model BAAI/bge-m3, chạy trên máy (GPU nếu có).

Vì sao chạy trên máy thay vì gọi API embedding: tài liệu là tài liệu nội bộ / bảo mật,
và embedding là bước phải đọc TỪNG trang của chúng. bge-m3 hỗ trợ nhiều ngôn ngữ
và xử lý tiếng Việt tốt.

Vector là gì: một dãy ~1024 con số đại diện cho "ý nghĩa" của đoạn văn. Hai đoạn có
ý gần nhau thì vector gần nhau, nhờ đó tìm được đoạn tài liệu liên quan dù câu hỏi
không dùng đúng từ trong tài liệu.
"""

from __future__ import annotations

from functools import lru_cache

import torch
from sentence_transformers import SentenceTransformer

from . import config


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    """Nạp model một lần cho mỗi lần chạy chương trình (lru_cache nhớ kết quả). Lần đầu chạy sẽ tải ~2 GB từ HuggingFace."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(config.EMBEDDING_MODEL, device=device)
    return model


def describe_device() -> str:
    """Trả về chuỗi mô tả đang chạy bằng GPU hay CPU (để in ra màn hình cho người dùng biết)."""
    if torch.cuda.is_available():
        return f"GPU ({torch.cuda.get_device_name(0)})"
    return "CPU (chậm hơn nhiều — kiểm tra lại bản cài torch CUDA)"


def embed_documents(texts: list[str], batch_size: int = 8) -> list[list[float]]:
    """Embedding cho nhiều đoạn tài liệu (dùng lúc nạp dữ liệu). Mỗi đoạn -> một vector."""
    model = get_model()
    if config.EMBED_DOC_PREFIX:  # với e5 thì thêm "passage: " trước mỗi đoạn
        texts = [config.EMBED_DOC_PREFIX + t for t in texts]
    vectors = model.encode(
        texts,
        batch_size=batch_size,           # xử lý 8 đoạn một lượt cho đỡ tốn VRAM
        normalize_embeddings=True,       # chuẩn hoá độ dài vector = 1 để so sánh bằng cosine
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    return vectors.tolist()


def embed_query(text: str) -> list[float]:
    """Embedding cho một câu hỏi (dùng lúc tìm kiếm). Trả về một vector."""
    model = get_model()
    if config.EMBED_QUERY_PREFIX:  # với e5 thì thêm "query: " trước câu hỏi
        text = config.EMBED_QUERY_PREFIX + text
    vector = model.encode(
        [text], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
    )
    return vector[0].tolist()
