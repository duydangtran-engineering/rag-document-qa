"""LLM chạy trên máy qua Ollama: phương án "offline / riêng tư" thay cho Gemini.

Khi đặt LLM_PROVIDER=ollama, câu hỏi VÀ các đoạn tài liệu tìm được chỉ gửi tới máy chủ
Ollama ngay trên máy này (http://localhost:11434), không bao giờ ra internet.

Hai chi tiết quan trọng khi dùng thật:
  - `num_ctx`: cửa sổ ngữ cảnh mặc định của Ollama nhỏ và nó CẮT bớt prompt một cách im
    lặng. Năm đoạn ~800 ký tự cộng system prompt cần ~3-4 nghìn token, nên luôn gửi
    OLLAMA_NUM_CTX (mặc định 8192).
  - Model có bước "suy nghĩ" (qwen3.5, gemma4, qwen3...) tốn phần lớn thời gian và token
    vào lập luận ẩn. Với các model đó code tự gửi "think": false để tắt bước này
    (hỏi Ollama qua /api/show xem model có hỗ trợ suy nghĩ không).
"""

from __future__ import annotations

import json
from functools import lru_cache

import httpx

from . import config


class OllamaError(RuntimeError):
    """Lỗi từ Ollama, kèm thông báo viết sẵn cho người dùng cuối đọc."""

    def __init__(self, message: str, status: int = 500):
        super().__init__(message)
        self.status = status   # mã HTTP để api.py trả về cho web


def _url(path: str) -> str:
    """Ghép địa chỉ máy chủ Ollama với đường dẫn API."""
    return config.OLLAMA_URL.rstrip("/") + path


def _unreachable() -> OllamaError:
    """Tạo thông báo lỗi hướng dẫn cài/mở Ollama khi không kết nối được."""
    return OllamaError(
        f"Không kết nối được Ollama tại {config.OLLAMA_URL}.\n"
        "Cài Ollama (https://ollama.com/download), mở ứng dụng Ollama rồi chạy "
        f"`ollama pull {config.OLLAMA_MODEL}`. Kiểm tra bằng `ollama list`.",
        status=503,
    )


def is_available() -> bool:
    """True nếu máy chủ Ollama có trả lời (dùng cho /api/status và các script đánh giá)."""
    try:
        return httpx.get(_url("/api/tags"), timeout=2.0).status_code == 200
    except httpx.HTTPError:
        return False


@lru_cache(maxsize=16)
def _supports_thinking(model: str) -> bool:
    """Hỏi Ollama xem model này có chế độ "suy nghĩ" không (nhớ kết quả cho mỗi model)."""
    try:
        resp = httpx.post(_url("/api/show"), json={"model": model}, timeout=10.0)
        return "thinking" in (resp.json().get("capabilities") or [])
    except Exception:
        return False   # không hỏi được thì coi như không có, gửi request như cũ


def installed_models() -> set[str]:
    """Tên các model đã tải về máy (`ollama list`). Ollama chưa chạy thì trả về tập rỗng."""
    try:
        data = httpx.get(_url("/api/tags"), timeout=2.0).json()
        return {m.get("name") for m in data.get("models", []) if m.get("name")}
    except Exception:
        return set()


def stream_chat(system: str, user: str, model: str | None = None):
    """Trả về câu trả lời từng mẩu một (generator) để web hiển thị chữ chạy dần.

    `model`: tên model Ollama người dùng chọn trên web; bỏ trống thì dùng OLLAMA_MODEL.
    """
    model = model or config.OLLAMA_MODEL
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},   # chỉ dẫn cách trả lời
            {"role": "user", "content": user},       # câu hỏi kèm các đoạn tài liệu
        ],
        "stream": True,
        "keep_alive": "10m",   # giữ model trong GPU 10 phút để các câu sau trả lời nhanh
        "options": {
            "temperature": 0.1,   # thấp = trả lời ổn định, ít "sáng tạo"
            "num_ctx": config.OLLAMA_NUM_CTX,
            "num_predict": 2048,  # tối đa 2048 token cho câu trả lời
        },
    }
    if _supports_thinking(model):
        payload["think"] = False   # tắt bước suy nghĩ ẩn: trả lời nhanh hơn, không hết token giữa chừng
    timeout = httpx.Timeout(config.OLLAMA_TIMEOUT, connect=5.0)
    try:
        with httpx.stream("POST", _url("/api/chat"), json=payload, timeout=timeout) as resp:
            if resp.status_code != 200:
                body = resp.read().decode("utf-8", "replace")[:300]
                if resp.status_code == 404:
                    # 404 = máy chưa tải model này về
                    raise OllamaError(
                        f"Ollama chưa có model '{model}'. "
                        f"Chạy `ollama pull {model}` rồi thử lại.\n\nChi tiết: {body}",
                        status=502,
                    )
                raise OllamaError(f"Ollama trả lỗi {resp.status_code}: {body}", status=502)
            # Ollama trả về từng dòng JSON, mỗi dòng chứa một mẩu chữ
            for line in resp.iter_lines():
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except ValueError:
                    continue
                if data.get("error"):
                    raise OllamaError(f"Ollama báo lỗi: {data['error']}", status=502)
                piece = (data.get("message") or {}).get("content") or ""
                if piece:
                    yield piece
                if data.get("done"):   # dòng cuối: đã trả lời xong
                    break
    except httpx.ConnectError as exc:
        raise _unreachable() from exc
    except httpx.TimeoutException as exc:
        raise OllamaError(
            f"Ollama không trả lời trong {config.OLLAMA_TIMEOUT:.0f} giây "
            "(lần đầu cần thời gian nạp model vào GPU). Thử lại, hoặc tăng OLLAMA_TIMEOUT trong .env.",
            status=504,
        ) from exc
    except httpx.HTTPError as exc:
        raise OllamaError(f"Lỗi kết nối tới Ollama: {exc}", status=502) from exc
