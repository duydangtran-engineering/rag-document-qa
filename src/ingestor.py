"""Nạp MỘT file đã lưu trên đĩa vào hệ thống, vừa làm vừa báo tiến độ.

`ingest.py` (chạy bằng dòng lệnh) embedding cả thư mục trong một lần gọi — hợp với việc
nạp hàng loạt một lần, nhưng không làm được thanh tiến độ. Module này dùng lại đúng
quy trình đọc -> cắt chunk -> embedding -> lưu, chỉ chia thành các bước nhỏ để mỗi bước
có thể báo ngược cho nơi gọi (chức năng upload của web) ngay khi nó xảy ra.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, TypedDict

from . import config, embedder, vector_store
from .chunker import chunk_blocks
from .loader import load_document

# Nhỏ hơn mức gộp ngầm định của ingest.py: mục đích ở đây là cập nhật tiến độ thường xuyên,
# không phải tốc độ tối đa. embed_documents() cũng nhận batch_size nên ta đưa đúng lát
# cắt mà vòng lặp đang xử lý.
EMBED_BATCH_SIZE = 8


class ProgressEvent(TypedDict, total=False):
    """Một thông báo tiến độ gửi cho giao diện web."""
    stage: str  # "loading" | "chunking" | "embedding" | "storing" | "done" | "error"
    message: str
    progress: float  # 0..100, chỉ có trong giai đoạn "embedding"
    chunks_created: int
    filename: str


def ingest_path(path: Path) -> Iterator[ProgressEvent]:
    """Đọc, cắt chunk, embedding và lưu một file; mỗi bước `yield` ra một ProgressEvent.

    Nơi gọi (api.py) phải lưu `path` xuống đĩa trước (thường vào config.DOCUMENTS_DIR)
    rồi mới gọi hàm này.
    """
    filename = path.name

    # Bước 1: đọc file thành các block văn bản (xem loader.py)
    yield {"stage": "loading", "message": f"Đang đọc {filename}..."}
    try:
        blocks = load_document(path)
    except Exception as exc:
        yield {"stage": "error", "message": f"Không đọc được {filename}: {exc}"}
        return

    if not blocks:
        yield {"stage": "error", "message": f"{filename} không có nội dung đọc được."}
        return

    # Bước 2: cắt thành các chunk (xem chunker.py)
    yield {
        "stage": "chunking",
        "message": f"Đã đọc {len(blocks)} trang, đang cắt chunk...",
    }
    chunks = chunk_blocks(blocks, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    if not chunks:
        yield {"stage": "error", "message": f"Không tạo được chunk nào từ {filename}."}
        return

    # Bước 3: embedding từng lô nhỏ, sau mỗi lô báo phần trăm tiến độ
    total = len(chunks)
    yield {
        "stage": "embedding",
        "message": f"Đang tạo embedding cho {total} chunk trên {embedder.describe_device()}...",
        "progress": 0,
    }

    texts = [c.embedding_text for c in chunks]
    vectors: list[list[float]] = []
    for start in range(0, total, EMBED_BATCH_SIZE):
        batch = texts[start:start + EMBED_BATCH_SIZE]
        vectors.extend(embedder.embed_documents(batch, batch_size=len(batch)))
        done = start + len(batch)
        yield {
            "stage": "embedding",
            "message": f"Đã embedding {done}/{total} chunk",
            "progress": round(done / total * 100, 1),
        }

    # Bước 4: lưu chunk + vector vào ChromaDB
    yield {"stage": "storing", "message": "Đang lưu vào vector database..."}
    # Thay thế chứ không nối thêm: một file upload hai lần (hoặc sửa rồi upload lại)
    # không được để lại các chunk cũ trong database.
    vector_store.delete_source(filename)
    vector_store.add_chunks(chunks, vectors)

    yield {
        "stage": "done",
        "message": f"Hoàn tất: {filename} — {total} chunk đã sẵn sàng để tra cứu.",
        "chunks_created": total,
        "filename": filename,
    }
