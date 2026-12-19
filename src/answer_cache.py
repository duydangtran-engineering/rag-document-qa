"""Ghi nhớ câu trả lời để hỏi lại cùng một câu thì không tốn thêm một lượt gọi Gemini.

Khi thử nghiệm và demo, các câu hỏi bị hỏi đi hỏi lại, mà gói miễn phí chỉ cho một số
ít lượt mỗi ngày cho mỗi model.

Khoá của cache gồm: câu hỏi đã chuẩn hoá + "dấu vân tay" của đúng những đoạn tài liệu
đã tìm được + system prompt. Vì vậy câu trả lời chỉ được dùng lại KHI model sẽ nhận
đúng cùng một đầu vào. Nạp lại tài liệu, đổi cấu hình tìm kiếm hoặc sửa prompt thì khoá
đổi theo và câu trả lời được sinh mới — không bao giờ bị trả lời cũ sau khi bạn sửa gì đó.

Lưu ở storage/answer_cache.json. Xoá file đó để dọn cache, hoặc đặt ANSWER_CACHE=0
trong .env để tắt hẳn.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import unicodedata

from . import config

PATH = config.STORAGE_DIR / "answer_cache.json"
MAX_ENTRIES = 1000   # giữ tối đa 1000 câu trả lời, quá thì xoá bớt câu cũ nhất

_lock = threading.Lock()    # khoá để nhiều luồng (web) không ghi file cùng lúc
_data: dict | None = None   # bản cache nạp trong bộ nhớ (None = chưa đọc file)


def _norm(question: str) -> str:
    """Chuẩn hoá câu hỏi (chữ thường, bỏ khoảng trắng thừa, bỏ dấu câu ở hai đầu)
    để "Câu hỏi?" và "câu hỏi" được coi là một."""
    text = unicodedata.normalize("NFC", question).lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text.strip(" \"'“”?.!\\")


def _key(question: str, chunks, salt: str) -> str:
    """Tạo khoá cache = băm SHA-1 của câu hỏi + các đoạn tìm được + salt (salt là
    "muối" để phân biệt, ví dụ khác model/khác prompt thì khác khoá)."""
    h = hashlib.sha1()
    h.update(_norm(question).encode("utf-8"))
    h.update(hashlib.sha1(salt.encode("utf-8")).digest())
    for c in chunks:
        h.update(f"|{c.number}|{c.source}|{c.page}|".encode("utf-8"))
        h.update(hashlib.sha1(c.text.encode("utf-8")).digest())
    return h.hexdigest()


def _load() -> dict:
    """Đọc file cache lần đầu (các lần sau dùng bản trong bộ nhớ). Lỗi/không có file thì bắt đầu với cache rỗng."""
    global _data
    if _data is None:
        try:
            _data = json.loads(PATH.read_text(encoding="utf-8"))
        except Exception:
            _data = {}
    return _data


def get(question: str, chunks, salt: str = "") -> dict | None:
    """Tra cache: trả về bản ghi (câu trả lời đã lưu) nếu có, không có thì None."""
    if not config.ANSWER_CACHE_ENABLED:
        return None
    with _lock:
        return _load().get(_key(question, chunks, salt))


def put(question: str, chunks, answer: str, model: str, salt: str = "") -> None:
    """Lưu một câu trả lời vào cache (và ghi ra file storage/answer_cache.json)."""
    if not config.ANSWER_CACHE_ENABLED or not answer.strip():
        return
    with _lock:
        data = _load()
        data[_key(question, chunks, salt)] = {
            "question": question, "answer": answer, "model": model, "created": int(time.time()),
        }
        if len(data) > MAX_ENTRIES:  # Quá nhiều thì xoá các bản ghi cũ nhất.
            for k in sorted(data, key=lambda k: data[k]["created"])[: len(data) - MAX_ENTRIES]:
                del data[k]
        try:
            PATH.parent.mkdir(parents=True, exist_ok=True)
            PATH.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        except Exception:
            pass  # Cache chỉ là tối ưu hoá; không bao giờ để nó làm hỏng một câu trả lời.
