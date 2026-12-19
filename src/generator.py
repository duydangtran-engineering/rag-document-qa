"""Sinh câu trả lời (bằng Gemini API hoặc model Ollama chạy trên máy), bám chặt vào các đoạn tài liệu đã tìm được.

LLM_PROVIDER=gemini (mặc định) dùng Gemini API; LLM_PROVIDER=ollama giữ mọi thứ trên
máy này (xem llm_ollama.py). Các ghi chú về dự phòng/thử lại bên dưới mô tả nhánh Gemini.

Toàn bộ giá trị của một hệ thống RAG là ở chỗ nó từ chối bịa ra điều không có.
System prompt (SYSTEM_PROMPT) bên dưới là hàng rào phòng thủ chính cho việc đó, nên hãy
coi nó như code thật chứ không phải phần trang trí.

Độ bền khi gặp sự cố, vì gói miễn phí nhỏ và đôi khi Google bị quá tải:
  - DỰ PHÒNG MODEL: thử GEMINI_MODEL trước, rồi lần lượt từng model trong GEMINI_FALLBACK_MODELS.
    Mỗi model có quota miễn phí RIÊNG, nên khi một model dính lỗi 429 (hết quota)
    thì model kế tiếp thường vẫn dùng được. Model đã hết quota bị bỏ qua cho đến khi quota được đặt lại.
  - THỬ LẠI: lỗi 503/quá tải được thử lại có chờ (2 giây, 5 giây) trước khi chuyển
    sang model kế tiếp — cả trong luồng trả lời từng chữ (streaming).
  - CACHE CÂU TRẢ LỜI: cùng một câu hỏi trên cùng các đoạn tài liệu đã tìm được thì trả về
    câu trả lời đã lưu ngay lập tức và không tốn lượt gọi nào (xem answer_cache.py).
"""

from __future__ import annotations

import json
import re
import threading
import time
from functools import lru_cache

from google import genai
from google.genai import types

from . import answer_cache, config, llm_ollama
from .retriever import RetrievedChunk, build_context

# SYSTEM_PROMPT: chỉ dẫn gửi cho LLM, quy định nó phải trả lời thế nào
# (chỉ dựa vào tài liệu, ghi trích dẫn [n], không biết thì từ chối, không dùng LaTeX...).
# Sửa các quy tắc ở đây là cách trực tiếp nhất để thay đổi hành vi của câu trả lời.
SYSTEM_PROMPT = """Bạn là trợ lý tra cứu tài liệu nội bộ. Nhiệm vụ của bạn là trả lời câu hỏi CHỈ dựa trên các đoạn trích được cung cấp.

QUY TẮC BẮT BUỘC:
1. Chỉ dùng thông tin có trong phần "TÀI LIỆU THAM KHẢO". Tuyệt đối không dùng kiến thức bên ngoài.
2. Sau mỗi ý, ghi số nguồn trong ngoặc vuông, ví dụ: [1] hoặc [2][3]. Mỗi khẳng định phải có ít nhất một trích dẫn.
3. Nếu tài liệu không chứa đủ thông tin để trả lời, hãy nói rõ: "Tôi không tìm thấy thông tin này trong tài liệu được cung cấp." Sau đó có thể gợi ý người dùng đặt câu hỏi cụ thể hơn. KHÔNG được đoán.
4. Nếu các đoạn trích mâu thuẫn nhau, hãy nêu rõ sự mâu thuẫn và trích dẫn cả hai nguồn.
5. Trả lời HOÀN TOÀN bằng tiếng Việt (chỉ giữ nguyên tên riêng, thuật ngữ, tên biến và công thức đúng như trong tài liệu; không chen từ tiếng Anh khác), ngắn gọn, đúng trọng tâm. Chỉ trả lời đúng điều được hỏi, không thêm những ý người dùng không hỏi. Với nội dung pháp lý hoặc y dược, giữ nguyên số liệu, tên điều khoản và thuật ngữ đúng như trong tài liệu; khi nói một quy định có hiệu lực hay áp dụng thế nào, ghi đúng điều/khoản được nói tới, không nhầm với điều/khoản chứa câu quy định đó.
6. Không mở đầu bằng câu xã giao. Đi thẳng vào câu trả lời.
7. TUYỆT ĐỐI KHÔNG dùng cú pháp LaTeX khi viết công thức (không dùng $, \\frac, \\text, \\times, ^, _, {}...), kể cả khi tài liệu gốc trình bày công thức bằng LaTeX. Giao diện hiển thị chỉ hiểu văn bản thường và Markdown cơ bản (in đậm, danh sách), không hiểu LaTeX. Hãy viết công thức bằng ký hiệu thường: phân số viết dạng "a / b" hoặc "a chia cho b", nhân dùng "x" hoặc "*", luỹ thừa viết "a^2" thành "a mũ 2" hoặc "a bình phương". Ví dụ: viết "Precision = TP / (TP + FP)" thay vì "$\\text{Precision} = \\frac{TP}{TP+FP}$".
8. Nếu câu hỏi yêu cầu tóm tắt, liệt kê toàn bộ, hoặc tổng hợp cả tài liệu, hãy mở đầu bằng đúng một câu: "Tóm tắt dựa trên các đoạn liên quan nhất tìm được, có thể chưa bao quát toàn bộ tài liệu." rồi mới trả lời."""

# USER_TEMPLATE: khuôn tin nhắn người dùng gửi LLM; {context} = các đoạn tài liệu, {question} = câu hỏi.
USER_TEMPLATE = """TÀI LIỆU THAM KHẢO:
{context}

CÂU HỎI: {question}

Trả lời dựa hoàn toàn trên tài liệu trên, có trích dẫn [số nguồn]."""

# Hiển thị khi tìm kiếm không thấy đoạn nào đủ liên quan (kể cả câu hỏi mà ngưỡng
# của reranker đã loại vì nằm ngoài phạm vi). Viết cho NGƯỜI DÙNG CUỐI đọc —
# lời nhắc "chạy python ingest.py" khi database rỗng nằm trong api.py.
NO_CONTEXT_ANSWER = (
    "Tôi không tìm thấy thông tin liên quan trong các tài liệu đã nạp. "
    "Câu hỏi có thể nằm ngoài phạm vi tài liệu; bạn thử diễn đạt lại cụ thể hơn."
)


class FriendlyError(RuntimeError):
    """Lỗi mà thông báo đã được viết sẵn cho người dùng cuối đọc.

    `status` là mã HTTP mà web API sẽ trả về."""

    def __init__(self, message: str, status: int = 500):
        super().__init__(message)
        self.status = status


@lru_cache(maxsize=1)
def get_client() -> genai.Client:
    """Tạo (một lần) đối tượng kết nối tới Gemini bằng GEMINI_API_KEY trong .env."""
    if not config.GEMINI_API_KEY:
        raise RuntimeError(
            "Chưa có GEMINI_API_KEY. Hãy tạo file .env từ .env.example và điền key "
            "lấy tại https://aistudio.google.com/apikey"
        )
    # timeout 180 s (tính bằng ms): Google quá tải đôi khi giữ kết nối mãi không trả lời;
    # có timeout thì câu đó báo lỗi và chương trình chạy tiếp thay vì treo.
    return genai.Client(api_key=config.GEMINI_API_KEY,
                        http_options=types.HttpOptions(timeout=180_000))


# ---------------------------------------------------------------------------
# Sổ theo dõi dự phòng model (model nào đang bị khoá vì hết quota)
# ---------------------------------------------------------------------------

_lock = threading.Lock()
_blocked_until: dict[str, float] = {}  # model -> thời điểm (time.time()) được phép thử lại


def candidate_models() -> list[str]:
    """Danh sách model sẽ thử theo thứ tự, bỏ qua những model đã biết là hết quota."""
    now = time.time()
    ordered = [config.GEMINI_MODEL] + [m for m in config.GEMINI_FALLBACK_MODELS
                                       if m != config.GEMINI_MODEL]
    with _lock:
        usable = [m for m in ordered if _blocked_until.get(m, 0) <= now]
    return usable


def _block(model: str, exc: Exception) -> None:
    """Ghi nhớ đừng gọi `model` nữa cho đến khi giới hạn của nó có lẽ đã được đặt lại."""
    message = str(exc)
    if "404" in message or "NOT_FOUND" in message:
        seconds = 24 * 3600          # Model đã bị khai tử / không dùng được với key này.
    elif "PerDay" in message:
        seconds = 6 * 3600           # Hết quota theo NGÀY: thử lại sau vài phút cũng vô ích.
    else:
        delay = re.search(r"retry in ([\d.]+)s", message)
        seconds = float(delay.group(1)) + 1 if delay else 60  # Giới hạn theo phút.
    with _lock:
        _blocked_until[model] = time.time() + seconds


def _is_quota(exc: Exception) -> bool:
    """Lỗi hết hạn mức (HTTP 429)?"""
    message = str(exc)
    return "429" in message or "RESOURCE_EXHAUSTED" in message


def _is_not_found(exc: Exception) -> bool:
    """Lỗi model không tồn tại (HTTP 404)?"""
    message = str(exc)
    return "404" in message or "NOT_FOUND" in message


def _is_invalid_argument(exc: Exception) -> bool:
    """True khi Gemini từ chối một trường trong cấu hình chứ không phải từ chối cả yêu cầu."""
    if _is_quota(exc) or _is_not_found(exc):
        return False  # Thông báo lỗi 429 có thể chứa "400" nằm trong một con số.
    message = str(exc)
    return "INVALID_ARGUMENT" in message or bool(re.match(r"^400\b", message))


# Trục trặc phía máy chủ, không phải lỗi của ta cũng không phải hết quota. Khác với 404 (sai model)
# hay 429 (hết quota), những lỗi này tự hết — nên ta chờ rồi thử lại.
TRANSIENT_STATUS = re.compile(r"^(500|502|503|504)\b")
TRANSIENT_NAMES = ("UNAVAILABLE", "INTERNAL", "DEADLINE_EXCEEDED", "overloaded")


def _is_transient(exc: Exception) -> bool:
    """Lỗi tạm thời phía Google (500/502/503/504, quá tải)?"""
    message = str(exc)
    return bool(TRANSIENT_STATUS.match(message)) or any(n in message for n in TRANSIENT_NAMES)


RETRY_DELAYS = (2.0, 5.0)  # chờ trước lần thử thứ 2 và thứ 3, CHỈ với model đầu tiên
# Khi Google quá tải thì thường là quá tải với mọi model cùng lúc. Thử hết từng model kèm thử lại
# khiến người dùng phải đợi ~50 giây để nhận cùng một lỗi, nên dừng sau khi có
# chừng này model báo "quá tải".
MAX_OVERLOADED_MODELS = 3


# ---------------------------------------------------------------------------
# Hồ sơ theo từng model: "model này chấp nhận những trường cấu hình tuỳ chọn nào"
# ---------------------------------------------------------------------------

PROFILE_PATH = config.STORAGE_DIR / "model_profile.json"
PROFILE_VERSION = 2  # Tăng số này mỗi khi danh sách do _attempts() trả về thay đổi.


def _read_profiles() -> dict:
    """Đọc file hồ sơ model; sai phiên bản hoặc không đọc được thì coi như chưa có gì."""
    try:
        data = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {"_version": PROFILE_VERSION}
    if data.get("_version") != PROFILE_VERSION:
        return {"_version": PROFILE_VERSION}  # Danh sách cấu hình đã đổi: dò lại từ đầu.
    return data


def _load_profile(model: str) -> int:
    """Số thứ tự cấu hình đã chạy được lần trước cho model này (0 nếu chưa biết)."""
    try:
        return max(0, int(_read_profiles().get(model, 0)))
    except Exception:
        return 0


def _save_profile(model: str, index: int) -> None:
    """Lưu lại cấu hình nào chạy được với model này, để lần sau khỏi phải thử lại từ đầu."""
    with _lock:
        profiles = _read_profiles()
        if profiles.get(model) == index:
            return
        profiles[model] = index
        try:
            PROFILE_PATH.parent.mkdir(parents=True, exist_ok=True)
            PROFILE_PATH.write_text(json.dumps(profiles, indent=2), encoding="utf-8")
        except Exception:
            pass  # Không ghi được cache thì cũng không đáng để làm hỏng câu trả lời.


def _attempts() -> list[dict]:
    """Cấu hình đầy đủ nhất xếp trước; mỗi lần thử lại thì bỏ bớt một trường tuỳ chọn.

    Trường nào được model chấp nhận thì thay đổi theo thời gian, và một trường bị từ chối
    chỉ trả về lỗi trống trơn "400 INVALID_ARGUMENT" mà không nói trường nào.
    """
    base = dict(
        system_instruction=SYSTEM_PROMPT,
        temperature=0.1,  # Thấp: ta muốn trích xuất trung thực, không cần sáng tạo.
        max_output_tokens=4096,
    )
    return [
        # Không dùng công cụ -> tắt tự gọi hàm; tắt cả token "suy nghĩ" ẩn,
        # vì chúng bị tính vào max_output_tokens và có thể làm câu trả lời bị rỗng.
        {**base,
         "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True),
         "thinking_config": types.ThinkingConfig(thinking_budget=0)},
        # Model mới từ chối tắt hẳn bước suy nghĩ nhưng chấp nhận "suy nghĩ ít nhất có thể".
        # Không có cấu hình này chúng suy nghĩ hết cỡ: đo được 15-25 giây
        # cho những câu trả lời vốn chỉ mất ~4 giây.
        {**base,
         "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True),
         "thinking_config": types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL)},
        {**base,
         "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True),
         "thinking_config": types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW)},
        # Chỉ giữ công tắc tắt tự gọi hàm; model muốn suy nghĩ bao nhiêu tuỳ ý.
        {**base,
         "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True)},
        base,
    ]


# ---------------------------------------------------------------------------
# Các hàm chính (api.py và các script đánh giá gọi những hàm này)
# ---------------------------------------------------------------------------

def _resolve(llm: str | None) -> tuple[str, str]:
    """Đổi lựa chọn trên web thành (provider, model Ollama).

    llm = None             -> theo .env (LLM_PROVIDER, OLLAMA_MODEL)
    llm = "gemini"         -> Gemini API
    llm = "ollama/<model>" -> Ollama với đúng model đó
    """
    if not llm:
        return config.LLM_PROVIDER, config.OLLAMA_MODEL
    if llm.startswith("ollama/"):
        return "ollama", llm.split("/", 1)[1]
    return "gemini", config.OLLAMA_MODEL


def _cache_salt(provider: str, ollama_model: str) -> str:
    """Một phần của khoá cache: cùng một câu hỏi nhưng do provider/model khác trả lời thì không được trùng khoá."""
    if provider == "ollama":
        return f"ollama:{ollama_model}|{SYSTEM_PROMPT}"
    return SYSTEM_PROMPT


def _stream_ollama(question, chunks, info, use_cache, model):
    """Nhánh Ollama của generate_answer_stream (model chạy trên máy, không có chuỗi dự phòng)."""
    prompt = USER_TEMPLATE.format(context=build_context(chunks), question=question)
    pieces: list[str] = []
    try:
        for text in llm_ollama.stream_chat(SYSTEM_PROMPT, prompt, model=model):
            pieces.append(text)
            yield text
    except llm_ollama.OllamaError as exc:
        raise FriendlyError(str(exc), status=exc.status) from exc
    info["model"] = f"ollama/{model}"
    answer = "".join(pieces)
    if pieces and use_cache and not is_refusal(answer):
        answer_cache.put(question, chunks, answer, info["model"], salt=_cache_salt("ollama", model))


def generate_answer(question: str, chunks: list[RetrievedChunk],
                    info: dict | None = None, use_cache: bool = True, llm: str | None = None) -> str:
    """Toàn bộ câu trả lời dưới dạng một chuỗi. `info` (không bắt buộc) sẽ nhận {"model", "cached"}."""
    return "".join(generate_answer_stream(question, chunks, info=info, use_cache=use_cache, llm=llm))


def generate_answer_stream(question: str, chunks: list[RetrievedChunk],
                           info: dict | None = None, use_cache: bool = True, llm: str | None = None):
    """Trả về (yield) câu trả lời từng mẩu một ngay khi Gemini sinh ra.

    Các bước dự phòng (cấu hình kế tiếp, thử lại, model kế tiếp) chỉ xảy ra KHI CHƯA GỬI
    GÌ RA. Một khi mẩu chữ đầu tiên đã đi ra thì ta gắn chặt với lần gọi đó.
    `info`, nếu được truyền vào, sẽ được điền model nào đã trả lời và câu trả lời có
    lấy từ cache không — giao diện web hiển thị cả hai.
    """
    info = info if info is not None else {}
    info.update(model=None, cached=False)
    provider, ollama_model = _resolve(llm)   # model người dùng chọn trên web (None = theo .env)
    salt = _cache_salt(provider, ollama_model)

    if not chunks:
        # Không tìm thấy đoạn nào liên quan: trả lời cố định, KHÔNG gọi LLM (cũng là cách từ chối câu ngoài tài liệu)
        yield NO_CONTEXT_ANSWER
        return

    if use_cache:
        # Đã có câu trả lời cho đúng cùng câu hỏi + cùng các đoạn? Dùng lại, khỏi gọi LLM.
        hit = answer_cache.get(question, chunks, salt=salt)
        if hit:
            info.update(model=hit.get("model"), cached=True)
            yield hit["answer"]
            return

    if provider == "ollama":
        # Chạy model trên máy qua Ollama thay vì Gemini
        yield from _stream_ollama(question, chunks, info, use_cache, ollama_model)
        return

    # Từ đây là nhánh Gemini: ghép prompt rồi thử lần lượt các model
    prompt = USER_TEMPLATE.format(context=build_context(chunks), question=question)
    models = candidate_models()
    if not models:
        raise FriendlyError(
            "Tất cả model Gemini đã cấu hình đều đang hết hạn mức (429). "
            "Thêm model khác vào GEMINI_FALLBACK_MODELS trong .env, hoặc chờ hạn mức được đặt lại.",
            status=429,
        )

    last_error: Exception | None = None
    tried: list[str] = []
    overloaded = 0
    for position, model in enumerate(models):
        tried.append(model)
        pieces: list[str] = []
        delays = RETRY_DELAYS if position == 0 else ()
        try:
            for text in _stream_one_model(model, prompt, delays):
                pieces.append(text)
                yield text
        except _Committed as committed:
            raise committed.original  # Chữ đã gửi đi rồi nên không thể đổi model được nữa.
        except Exception as exc:
            last_error = exc
            if _is_quota(exc) or _is_not_found(exc):
                _block(model, exc)
                print(f"[generator] {model}: {'hết hạn mức' if _is_quota(exc) else 'không dùng được'}"
                      f" -> thử model kế tiếp")
                continue
            if _is_transient(exc):
                overloaded += 1
                print(f"[generator] {model}: quá tải ({str(exc)[:80]})")
                if overloaded >= MAX_OVERLOADED_MODELS:
                    break
                continue
            print(f"[generator] {model}: lỗi {str(exc)[:200]}")
            raise explain_api_error(exc, model, tried) from exc

        if pieces:
            info["model"] = model
            # Câu từ chối không được lưu cache: model kế tiếp, hoặc chính model này lần sau,
            # rất có thể tìm ra đáp án trong cùng các đoạn đó.
            if use_cache and not is_refusal("".join(pieces)):
                answer_cache.put(question, chunks, "".join(pieces), model, salt=salt)
            return
        # Model nhận yêu cầu nhưng không sinh ra chữ nào: thử model kế tiếp.

    if last_error is not None:
        raise explain_api_error(last_error, tried[-1], tried) from last_error
    yield NO_CONTEXT_ANSWER


def is_refusal(answer: str) -> bool:
    """Câu trả lời này có phải là lời từ chối ("Tôi không tìm thấy thông tin...") không?"""
    text = answer.lower()
    return "không tìm thấy thông tin" in text or "không tìm thấy thông tin này" in text


class _Committed(Exception):
    """Bọc một lỗi xảy ra sau khi chữ đã được gửi một phần cho client."""

    def __init__(self, original: Exception):
        super().__init__(str(original))
        self.original = original


def _stream_one_model(model: str, prompt: str, delays: tuple = RETRY_DELAYS):
    """Stream câu trả lời từ MỘT model: thử các biến thể cấu hình, gặp quá tải thì chờ rồi thử lại."""
    attempts = _attempts()
    start = _load_profile(model)
    offset = 0
    tries = 0
    while start + offset < len(attempts):
        index = start + offset
        sent_any = False
        try:
            stream = get_client().models.generate_content_stream(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(**attempts[index]),
            )
            for chunk in stream:
                text = getattr(chunk, "text", None) or ""
                if not text:
                    continue
                if not sent_any:
                    _save_profile(model, index)
                    sent_any = True
                yield text
            return  # Xong (có thể không có chữ nào — nơi gọi sẽ xử lý trường hợp đó).
        except Exception as exc:
            if sent_any:
                raise _Committed(exc) from exc
            if _is_invalid_argument(exc):
                offset += 1          # Bỏ một trường cấu hình tuỳ chọn rồi thử lại.
                continue
            if _is_transient(exc) and tries < len(delays):
                time.sleep(delays[tries])
                tries += 1
                continue
            raise
    raise RuntimeError(f"400 INVALID_ARGUMENT: model {model} từ chối mọi cấu hình gửi lên.")


def http_status_for(exc: Exception) -> int:
    """Đổi một lỗi của SDK thành mã HTTP mà web API nên trả về.

    Quyết định dựa trên lỗi GỐC, không bao giờ dựa vào thông báo đã dịch —
    câu tiếng Việt cho lỗi 503 có nhắc đến chữ "quota" và nếu không sẽ bị hiểu
    nhầm là lỗi giới hạn lượt gọi.
    """
    if isinstance(exc, FriendlyError):
        return exc.status
    if _is_quota(exc):
        return 429  # Quá nhiều yêu cầu (hết quota)
    if _is_transient(exc):
        return 503  # Dịch vụ tạm thời không khả dụng
    if _is_not_found(exc):
        return 502  # Bad Gateway: phía Google cấu hình sai (ví dụ model đã bị khai tử), không phải quá tải
    return 500


def explain_api_error(exc: Exception, model: str | None = None,
                      tried: list[str] | None = None) -> Exception:
    """Biến lỗi API thành lời hướng dẫn mà người dùng làm theo được.

    Để public vì api.py cũng cần: máy chủ web không bao giờ được để lỗi thô của SDK
    lọt ra khỏi một endpoint.
    """
    message = str(exc)
    model = model or config.GEMINI_MODEL
    tried_list = tried or [model]
    tried_str = ", ".join(tried_list)

    if isinstance(exc, FriendlyError):
        return exc  # Đã viết sẵn cho người dùng đọc.

    if _is_not_found(exc):
        return FriendlyError(
            f"Model '{model}' không dùng được (Google thường khai tử model cũ).\n"
            f"Chạy `python list_models.py` để xem model nào còn khả dụng, "
            f"rồi sửa GEMINI_MODEL / GEMINI_FALLBACK_MODELS trong file .env.\n\nChi tiết: {message}",
            status=502,
        )

    if _is_quota(exc):
        limit = re.search(r"limit:\s*(\d+)", message)
        per_day = "PerDay" in message
        lines = [f"Đã hết hạn mức miễn phí của Gemini ở mọi model còn dùng được ({tried_str})."]
        if limit:
            scope = "mỗi NGÀY" if per_day else "mỗi phút"
            lines.append(f"Hạn mức của model cuối cùng: {limit.group(1)} request {scope}.")
        lines.append(
            "Thêm model khác vào GEMINI_FALLBACK_MODELS trong .env (xem `python list_models.py`) "
            "hoặc chờ hạn mức được đặt lại. Xem hạn mức thực tế tại https://ai.dev/rate-limit"
        )
        return FriendlyError("\n".join(lines), status=429)

    if _is_transient(exc):
        return FriendlyError(
            f"Máy chủ Gemini đang quá tải (503). Đã thử {len(tried_list)} model ({tried_str}); "
            f"model đầu tiên được thử lại {len(RETRY_DELAYS) + 1} lần, nhưng vẫn không được.\n"
            "Đây là sự cố phía Google, không phải lỗi code. Đợi vài phút rồi hỏi lại.",
            status=503,
        )

    return exc
