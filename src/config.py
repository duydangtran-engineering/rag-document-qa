"""Cấu hình trung tâm của hệ thống.

Mọi tham số có thể chỉnh đều nằm ở đây và được đọc từ file `.env` (nếu .env không
khai báo thì dùng giá trị mặc định ghi bên dưới). Các file khác trong src/ chỉ việc
`from . import config` rồi dùng `config.TEN_THAM_SO`.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Thư mục gốc của dự án = thư mục cha của src/
ROOT_DIR = Path(__file__).resolve().parent.parent

# Đọc file .env (chứa GEMINI_API_KEY và các tham số ghi đè) vào biến môi trường
load_dotenv(ROOT_DIR / ".env")


def _flag(name: str, default: str) -> bool:
    """Đọc một công tắc bật/tắt từ .env: "0", "false", "no", "off" hoặc rỗng = TẮT, còn lại = BẬT."""
    return os.getenv(name, default).strip().lower() not in {"0", "false", "no", "off", ""}


# --- Đường dẫn ---
DOCUMENTS_DIR = ROOT_DIR / "data" / "documents"   # nơi để các file PDF tài liệu
STORAGE_DIR = ROOT_DIR / "storage"                # nơi lưu dữ liệu sinh ra (database, cache)
# RAG_STORE_DIR cho phép mỗi cấu hình thí nghiệm có database riêng (eval/run_compare.py dùng),
# nhờ vậy chạy thí nghiệm không làm hỏng database mà web đang dùng.
_store = os.getenv("RAG_STORE_DIR", "").strip()
CHROMA_DIR = Path(_store) if _store else STORAGE_DIR / "chroma"
COLLECTION_NAME = "internal_docs"   # tên "bảng" trong ChromaDB chứa các chunk
# File viết tắt bổ sung (tuỳ chọn) cho bước mở rộng câu hỏi, xem src/query_expansion.py
ABBREVIATIONS_FILE = ROOT_DIR / "data" / "abbreviations.json"

# --- Các model ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
# Danh sách model dự phòng, thử lần lượt khi GEMINI_MODEL hết quota (lỗi 429), không tồn tại (404)
# hoặc quá tải (503). Mỗi model có quota miễn phí riêng. Ngăn cách bằng dấu phẩy trong .env.
GEMINI_FALLBACK_MODELS = [
    m.strip() for m in os.getenv("GEMINI_FALLBACK_MODELS", "").split(",") if m.strip()
]
# Dùng lại câu trả lời đã lưu khi cùng một câu hỏi tìm ra đúng cùng các đoạn tài liệu
# (tiết kiệm quota Gemini, xem src/answer_cache.py).
ANSWER_CACHE_ENABLED = _flag("ANSWER_CACHE", "1")
# Model embedding: biến đoạn văn thành vector số để tìm theo ý nghĩa
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")

# --- Cắt tài liệu thành chunk ---
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 800))       # độ dài tối đa một chunk (ký tự)
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 150))  # phần gối đầu giữa hai chunk liền nhau
# Chunk ngắn hơn mức này coi như không chứa đáp án (chỉ có số trang, dòng bìa...)
# và bị bỏ khi nạp dữ liệu.
MIN_CHUNK_CHARS = int(os.getenv("MIN_CHUNK_CHARS", 60))
# Gắn cả đường dẫn mục ("PHẦN II > II. THỰC TRẠNG > 1. THAM GIA") vào đầu mỗi chunk
# trước khi embedding / rerank. 0 = chỉ gắn mục sâu nhất (cách cũ).
HEADING_PATH = _flag("HEADING_PATH", "1")

# --- Truy hồi (tìm đoạn tài liệu liên quan) ---
TOP_K = int(os.getenv("TOP_K", 5))   # số đoạn cuối cùng gửi cho LLM

# Chunk có khoảng cách cosine lớn hơn mức này bị coi là không liên quan.
# 0.0 = giống hệt, 2.0 = đối lập hoàn toàn. Chỉnh lại sau khi xem kết quả thật.
MAX_DISTANCE = float(os.getenv("MAX_DISTANCE", 1.0))

# Vì chunk bị cắt theo độ dài cố định nên một danh sách liệt kê có thể bị cắt làm đôi.
# Do đó sau khi tìm xong, ta lấy thêm các chunk nằm kề trước/sau những đoạn tốt nhất,
# để model thấy được cả danh sách thay vì chỉ đếm được một nửa. 0 = tắt tính năng này.
NEIGHBOR_WINDOW = int(os.getenv("NEIGHBOR_WINDOW", 1))
# Chỉ mở rộng quanh những đoạn mạnh nhất (tính theo từng ý của câu hỏi),
# nếu không thì ngữ cảnh phình gấp 3 lần mà vô ích.
NEIGHBOR_ANCHORS = int(os.getenv("NEIGHBOR_ANCHORS", 3))

# --- Xếp hạng lại (cross-encoder chạy trên máy, xem src/reranker.py) ---
RERANK_ENABLED = _flag("RERANK_ENABLED", "1")
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
# Số ứng viên từ bước tìm kiếm ban đầu mà reranker chấm lại, trước khi giữ lại TOP_K đoạn.
RERANK_CANDIDATES = int(os.getenv("RERANK_CANDIDATES", 20))
# Đoạn có điểm thấp hơn mức này bị loại (0.0 = giữ hết). Chọn giá trị dựa vào phần
# "threshold" khi chạy `python eval/eval_retrieval.py`. Đây cũng là cách hệ thống từ chối
# câu hỏi ngoài tài liệu: không đoạn nào đủ điểm thì không có gì để trả lời.
RERANK_MIN_SCORE = float(os.getenv("RERANK_MIN_SCORE", 0.0))
RERANK_MAX_LENGTH = int(os.getenv("RERANK_MAX_LENGTH", 512))   # số token tối đa reranker đọc mỗi cặp
RERANK_BATCH_SIZE = int(os.getenv("RERANK_BATCH_SIZE", 16))    # chấm bao nhiêu cặp một lượt (tuỳ VRAM)

# --- Tìm kiếm lai: vector + BM25 (từ khoá), trộn bằng Reciprocal Rank Fusion (RRF) ---
# Mặc định TẮT trong code (trên bộ 43 câu cũ nó không tăng độ chính xác mà tốn thêm ~100 ms/câu).
# Nhưng sau khi thêm tài liệu có nhiều bảng số liệu, bật lên giúp tìm đúng số và tên riêng,
# nên file .env của dự án đang để HYBRID_ENABLED=1.
HYBRID_ENABLED = _flag("HYBRID_ENABLED", "0")
# RRF: điểm = tổng theo hai bảng xếp hạng của 1 / (RRF_K + thứ hạng). 60 là giá trị thông dụng;
# K lớn thì hai danh sách có trọng số ngang nhau hơn, K nhỏ thì thưởng nhiều cho hạng 1.
RRF_K = int(os.getenv("RRF_K", 60))

# --- Các công tắc thí nghiệm (eval/run_compare.py bật/tắt để dựng "RAG cơ bản" so sánh) ---
# Mặc định bên dưới đều là hệ thống ĐẦY ĐỦ. Tắt hết sẽ ra bản cơ sở (baseline):
# chữ PDF thô, cắt theo độ dài cố định, chỉ tìm bằng vector, không reranker.
# Tắt CLEAN_LOADER = đọc PDF nguyên trạng: giữ header/footer, trang mục lục, bảng thành chữ rời rạc.
CLEAN_LOADER = _flag("CLEAN_LOADER", "1")
# smart = cắt tại ranh giới đoạn / tiêu đề và giữ đường dẫn mục.
# fixed = cứ CHUNK_SIZE ký tự cắt một lần (có CHUNK_OVERLAP), không quan tâm cấu trúc.
CHUNK_MODE = os.getenv("CHUNK_MODE", "smart").strip().lower()
# Viết đầy đủ các từ viết tắt trong câu hỏi / tách câu hỏi nhiều ý thành nhiều câu nhỏ (retriever.py).
QUERY_EXPANSION = _flag("QUERY_EXPANSION", "1")
SPLIT_QUESTIONS = _flag("SPLIT_QUESTIONS", "1")
# Một số model embedding cần tiền tố, ví dụ multilingual-e5 cần "query: " trước câu hỏi
# và "passage: " trước mỗi chunk. bge-m3 không cần (để trống).
EMBED_QUERY_PREFIX = os.getenv("EMBED_QUERY_PREFIX", "")
EMBED_DOC_PREFIX = os.getenv("EMBED_DOC_PREFIX", "")

# --- LLM nào viết câu trả lời: "gemini" (API trên mạng) hoặc "ollama" (chạy trên máy, hoàn toàn offline) ---
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma4:12b")   # model Ollama mặc định
# Các model Ollama hiện trong nút chọn model trên web (phải tải trước bằng `ollama pull <tên>`)
OLLAMA_MODELS = [m.strip() for m in os.getenv("OLLAMA_MODELS", "gemma4:12b,qwen3.5:9b").split(",") if m.strip()]
# Cửa sổ ngữ cảnh mặc định của Ollama nhỏ và sẽ lặng lẽ CẮT bớt prompt dài. Một câu hỏi
# kèm 5-9 chunk ~800 ký tự cần khoảng 3-4 nghìn token, nên phải xin nhiều hơn.
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", 8192))
OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", 180))   # chờ Ollama tối đa bao nhiêu giây

# Các định dạng file được phép nạp
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


def ensure_dirs() -> None:
    """Tạo các thư mục cần thiết nếu chưa có."""
    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
