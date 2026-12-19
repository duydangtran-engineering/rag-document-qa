"""Xếp hạng lại bằng cross-encoder BAAI/bge-reranker-v2-m3, chạy trên máy (GPU).

Vì sao cần thêm một model nữa sau bước tìm bằng embedding:
model embedding (bi-encoder) biến câu hỏi và từng chunk thành vector RIÊNG RẼ rồi mới
so sánh. Cách đó đủ nhanh để quét cả database nhưng khá thô — khi đánh giá, đoạn đúng
nhiều lần nằm ở hạng 6, 7, 11, 13, sau những đoạn chỉ trùng từ vựng
("nghèo, cận nghèo" -> thống kê thu nhập).

Cross-encoder đọc câu hỏi và MỘT chunk CÙNG LÚC rồi cho ra một điểm liên quan. Chính xác
hơn nhiều, nhưng quá chậm để chạy trên 450 chunk — nên chỉ dùng cho ~20 ứng viên mà
bước tìm trước đã chọn, rồi giữ vài đoạn tốt nhất. Chi phí điển hình trên RTX 3060:
~100-300 ms mỗi câu hỏi.

Điểm là số kiểu xác suất trong [0, 1] (qua sigmoid), và nó cũng phân biệt "có trong tài
liệu" với "không có trong tài liệu" tốt hơn độ tương đồng cosine. Đó là cơ sở của việc từ
chối câu hỏi ngoài tài liệu (RERANK_MIN_SCORE trong config.py).
"""

from __future__ import annotations

from functools import lru_cache

import torch
from sentence_transformers import CrossEncoder

from . import config


@lru_cache(maxsize=1)
def get_model() -> CrossEncoder:
    """Nạp model một lần cho mỗi lần chạy. Lần đầu chạy tải ~2.2 GB từ HuggingFace."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    kwargs = dict(device=device, max_length=config.RERANK_MAX_LENGTH)
    if device == "cuda":
        # Độ chính xác một nửa (float16): tốn một nửa VRAM, nhanh gấp ~2, thứ hạng không đổi.
        try:
            return CrossEncoder(config.RERANK_MODEL,
                                model_kwargs={"torch_dtype": torch.float16}, **kwargs)
        except Exception:
            pass  # Không được thì rơi xuống dùng độ chính xác mặc định ở dưới.
    return CrossEncoder(config.RERANK_MODEL, **kwargs)


def score(query: str, passages: list[str]) -> list[float]:
    """Chấm điểm mức liên quan của từng đoạn với câu hỏi, điểm càng cao càng liên quan."""
    if not passages:
        return []
    scores = get_model().predict(
        [(query, p) for p in passages],   # mỗi cặp = (câu hỏi, một đoạn)
        batch_size=config.RERANK_BATCH_SIZE,
        show_progress_bar=False,
    )
    return [float(s) for s in scores]
