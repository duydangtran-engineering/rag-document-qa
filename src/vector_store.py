"""Cơ sở dữ liệu vector lưu lâu dài (ChromaDB), nằm trên đĩa ở storage/chroma.

Ta tự đưa embedding vào thay vì để Chroma tự tính, để model embedding luôn do ta kiểm soát.
Mỗi bản ghi gồm: id, văn bản chunk, metadata (file nguồn, trang, mục...) và vector.
"""

from __future__ import annotations

import chromadb
from chromadb.config import Settings

from . import config
from .chunker import Chunk


# Tăng lên mỗi lần ghi, để các cấu trúc trong bộ nhớ dựng từ database (chỉ mục BM25)
# biết khi nào cần dựng lại.
_version = 0


def version() -> int:
    """Số phiên bản hiện tại của database (đổi mỗi khi có ghi/xoá)."""
    return _version


def get_collection():
    """Mở (hoặc tạo nếu chưa có) "bảng" chứa các chunk. Khoảng cách dùng là cosine."""
    client = chromadb.PersistentClient(
        path=str(config.CHROMA_DIR),
        settings=Settings(anonymized_telemetry=False, allow_reset=True),
    )
    return client.get_or_create_collection(
        name=config.COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def reset_collection() -> None:
    """Xoá sạch toàn bộ chunk (dùng khi chạy `ingest.py --reset` để nạp lại từ đầu)."""
    client = chromadb.PersistentClient(
        path=str(config.CHROMA_DIR),
        settings=Settings(anonymized_telemetry=False, allow_reset=True),
    )
    global _version
    _version += 1
    try:
        client.delete_collection(config.COLLECTION_NAME)
    except Exception:
        pass  # Cài mới chưa có gì để xoá.


def add_chunks(chunks: list[Chunk], embeddings: list[list[float]]) -> None:
    """Lưu các chunk cùng vector của chúng. upsert = chưa có thì thêm, có rồi (cùng id) thì ghi đè."""
    global _version
    _version += 1
    collection = get_collection()
    collection.upsert(
        ids=[c.id for c in chunks],
        documents=[c.text for c in chunks],
        metadatas=[c.metadata() for c in chunks],
        embeddings=embeddings,
    )


def delete_source(source: str) -> int:
    """Xoá mọi chunk đến từ một file. Trả về số chunk đã xoá.

    Cần thiết để việc upload lại (hoặc nạp lại) một file THAY THẾ các chunk của nó. Id của
    chunk chứa nội dung chunk, nên nếu không xoá thì tài liệu đã sửa sẽ để lại chunk cũ
    nằm cạnh chunk mới trong database, và câu trả lời sẽ trích dẫn cả hai.
    """
    global _version
    _version += 1
    collection = get_collection()
    found = collection.get(where={"source": {"$eq": source}}, include=[])
    ids = found["ids"]
    if ids:
        collection.delete(ids=ids)
    return len(ids)


def count() -> int:
    """Tổng số chunk đang lưu."""
    return get_collection().count()


def get_by_index(source: str, index: int) -> dict | None:
    """Lấy một chunk theo vị trí của nó trong tài liệu, không phải theo độ giống.

    Dùng để kéo thêm chunk kề bên, giúp đọc nguyên vẹn đoạn chữ bị cắt ngang ranh giới chunk.
    """
    collection = get_collection()
    result = collection.get(
        where={"$and": [{"source": {"$eq": source}}, {"index": {"$eq": index}}]},
        include=["documents", "metadatas"],
        limit=1,
    )
    if not result["ids"]:
        return None
    return {
        "text": result["documents"][0],
        "metadata": result["metadatas"][0],
        "distance": None,  # Không phải kết quả tìm theo độ giống; nó chỉ đi kèm để làm ngữ cảnh.
    }


def all_chunks() -> list[dict]:
    """Mọi chunk đang lưu dưới dạng {id, text, metadata} (dùng để dựng chỉ mục BM25)."""
    result = get_collection().get(include=["documents", "metadatas"])
    return [
        {"id": i, "text": t, "metadata": m}
        for i, t, m in zip(result["ids"], result["documents"], result["metadatas"])
    ]


def get_by_ids(ids: list[str], query_embedding: list[float]) -> list[dict]:
    """Các chunk tìm được bằng từ khoá (BM25) chứ không phải bằng vector, trả về cùng dạng như search().

    Khoảng cách cosine của chúng tới câu hỏi được tính ở đây để có thể lọc và hiển thị
    y như kết quả tìm bằng vector (embedding đã chuẩn hoá nên cosine chính là tích vô hướng).
    """
    if not ids:
        return []
    import numpy as np

    result = get_collection().get(ids=ids, include=["documents", "metadatas", "embeddings"])
    query = np.asarray(query_embedding, dtype=float)
    hits = []
    for i, text, metadata, emb in zip(result["ids"], result["documents"],
                                      result["metadatas"], result["embeddings"]):
        emb = np.asarray(emb, dtype=float)
        cosine = float(emb @ query / (np.linalg.norm(emb) * np.linalg.norm(query) + 1e-12))
        hits.append({"id": i, "text": text, "metadata": metadata, "distance": 1.0 - cosine})
    return hits


def search(query_embedding: list[float], top_k: int) -> list[dict]:
    """Tìm các chunk gần câu hỏi nhất theo vector, mỗi kết quả là {text, metadata, distance}
    (distance càng nhỏ càng giống)."""
    collection = get_collection()
    if collection.count() == 0:
        return []

    result = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    hits: list[dict] = []
    for chunk_id, text, metadata, distance in zip(
        result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        hits.append({"id": chunk_id, "text": text, "metadata": metadata, "distance": distance})
    return hits
