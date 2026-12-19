"""Tìm theo từ khoá (BM25) trên các chunk đã lưu, bổ sung cho tìm kiếm bằng vector.

Vì sao cần: embedding nắm bắt Ý NGHĨA nên rất tốt khi "cùng một ý nói bằng lời khác",
nhưng lại mờ với câu chữ chính xác. Câu "khi nào luật mới bắt đầu áp dụng" chỉ khớp được
với câu "có hiệu lực thi hành từ ngày ..." qua ý nghĩa; còn một con số, một mã
("khoản 2 Điều 3", "mAP") hay một tên riêng có thể bị loãng trong vector 1024 số.
BM25 thì ngược lại: chỉ đếm từ, nhưng đếm chính xác. Chạy cả hai rồi trộn hai bảng xếp
hạng (xem retriever.candidates) thì điểm yếu của bên này được bên kia bù.

BM25 tóm tắt trong một dòng: điểm(chunk) = tổng theo các từ trong câu hỏi của
    idf(từ) * tf*(k1+1) / (tf + k1*(1 - b + b*độ_dài/độ_dài_trung_bình))
  idf : từ hiếm có giá trị hơn từ phổ biến ("của" ~ 0, "thẩm định" cao)
  tf  : từ xuất hiện càng nhiều trong chunk càng tốt, nhưng tăng chậm dần (hệ số k1)
  độ dài: chunk dài bị trừ điểm nhẹ (hệ số b)

Từ tiếng Việt phần lớn gồm 2 âm tiết viết cách nhau ("hiệu lực", "thẩm định") nên ta
đánh chỉ mục cả âm tiết đơn LẪN cặp hai âm tiết đứng cạnh nhau.

Tất cả chạy trong bộ nhớ trên CPU: vài trăm chunk được đánh chỉ mục trong vài mili-giây,
không cần dịch vụ thêm, không tốn thêm lượt gọi API.
"""

from __future__ import annotations

import math
import re
import threading
import unicodedata
from collections import Counter, defaultdict

from . import config

K1 = 1.5    # độ "bão hoà" của tf (tham số BM25)
B = 0.75    # mức phạt chunk dài (tham số BM25)
_TOKEN = re.compile(r"\w+", re.UNICODE)   # một "từ" = dãy chữ/số liền nhau


def tokenize(text: str) -> list[str]:
    """Tách văn bản thành các token: từng âm tiết + từng cặp âm tiết liền kề (viết thường)."""
    words = _TOKEN.findall(unicodedata.normalize("NFC", text).lower())
    return words + [f"{a} {b}" for a, b in zip(words, words[1:])]


class BM25Index:
    """Chỉ mục BM25: với mỗi token, nhớ nó xuất hiện ở chunk nào và bao nhiêu lần."""

    def __init__(self, ids: list[str], texts: list[str]) -> None:
        self.ids = ids   # id của từng chunk, cùng thứ tự với texts
        # postings[token] = [(số thứ tự chunk, số lần token xuất hiện trong chunk), ...]
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.lengths: list[int] = []   # độ dài (số token) của từng chunk
        for doc, text in enumerate(texts):
            counts = Counter(tokenize(text))
            self.lengths.append(sum(counts.values()))
            for token, tf in counts.items():
                self.postings[token].append((doc, tf))
        self.avg_len = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        """Trả về k chunk điểm cao nhất cho câu hỏi, dạng [(id chunk, điểm BM25), ...]."""
        n = len(self.ids)
        scores: dict[int, float] = defaultdict(float)
        for token in set(tokenize(query)):
            posting = self.postings.get(token)
            if not posting:
                continue   # token này không có trong chunk nào
            # idf: token càng hiếm (xuất hiện ở ít chunk) thì càng nặng điểm
            idf = math.log(1 + (n - len(posting) + 0.5) / (len(posting) + 0.5))
            for doc, tf in posting:
                norm = 1 - B + B * self.lengths[doc] / self.avg_len
                scores[doc] += idf * tf * (K1 + 1) / (tf + K1 * norm)
        best = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:k]
        return [(self.ids[doc], score) for doc, score in best]


def chunk_text_for_index(text: str, metadata: dict) -> str:
    """Văn bản mà BM25 đọc: có cả đường dẫn mục, để tìm được "Điều 23" theo tiêu đề của nó."""
    label = (metadata.get("path") if config.HEADING_PATH else None) or metadata.get("heading") or ""
    return f"{label}\n{text}" if label else text


_lock = threading.Lock()          # khoá tránh hai luồng cùng dựng chỉ mục
_index: BM25Index | None = None   # chỉ mục hiện tại (None = chưa dựng)
_key: tuple | None = None         # "phiên bản" database lúc dựng chỉ mục


def get_index() -> BM25Index:
    """Lấy chỉ mục; tự dựng lại mỗi khi database thay đổi (upload, nạp lại)."""
    global _index, _key
    from . import vector_store

    key = (vector_store.version(), vector_store.count())
    with _lock:
        if _index is None or key != _key:
            rows = vector_store.all_chunks()
            _index = BM25Index(
                [r["id"] for r in rows],
                [chunk_text_for_index(r["text"], r["metadata"]) for r in rows],
            )
            _key = key
        return _index


def search(query: str, k: int) -> list[tuple[str, float]]:
    """Tìm theo từ khoá: k chunk khớp nhất với câu hỏi."""
    return get_index().search(query, k)
