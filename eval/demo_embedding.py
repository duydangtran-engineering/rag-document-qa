"""Demo để báo cáo: bge-m3 đổi chữ thành vector 1024 số, rồi so sánh bằng cosine.

Chạy từ thư mục gốc dự án (đã activate .venv):

    python eval/demo_embedding.py                      # phần 2 dùng câu hỏi mẫu
    python eval/demo_embedding.py "Câu hỏi của bạn"    # phần 2 dùng câu hỏi của bạn

PHẦN 1 (không cần database): lấy 3 câu, cho bge-m3 đổi thành vector, rồi so sánh từng cặp.
PHẦN 2 (cần đã chạy ingest.py): đúng quy trình hệ thống làm khi có người hỏi,
        tìm trong ChromaDB các đoạn có vector gần vector câu hỏi nhất.
"""

import sys
from pathlib import Path

# cho phép chạy file này trực tiếp: thêm thư mục gốc dự án vào đường tìm module
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from rich.console import Console
from rich.table import Table

from src import config, embedder, vector_store

try:  # PowerShell trên Windows đôi khi không in được tiếng Việt nếu thiếu dòng này
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

console = Console()


def say(text: str = "") -> None:
    """In chữ thường, không để rich hiểu nhầm dấu [ ] là định dạng."""
    console.print(text, markup=False, highlight=False)


def words(text: str) -> set[str]:
    """Tập các từ (âm tiết) trong câu, viết thường, bỏ dấu câu ở hai đầu."""
    return {w.strip(".,?!;:").lower() for w in text.split() if w.strip(".,?!;:")}


# --------------------------------------------------------------------------- #
# PHẦN 1: từ chữ đến vector, rồi so sánh
# --------------------------------------------------------------------------- #
def part1() -> None:
    console.rule("PHẦN 1: bge-m3 đổi chữ thành vector 1024 số")
    sentences = [
        "Khi nào luật bắt đầu áp dụng?",                                   # câu hỏi
        "Bộ luật này có hiệu lực thi hành từ ngày 01 tháng 01 năm 2018.",  # cùng ý, khác từ
        "Hôm nay trời nắng đẹp, em muốn đi biển.",                         # khác ý hoàn toàn
    ]
    model = embedder.get_model()

    # Bước 1: cắt câu thành các mảnh (token). Dấu _ đánh dấu chỗ bắt đầu một từ.
    say("Bước 1: cắt câu thành các mảnh (token)")
    for s in sentences:
        tokens = model.tokenizer.tokenize(s)
        say(f"  {s}")
        say(f"    -> {len(tokens)} mảnh: " + " | ".join(t.replace("\u2581", "_") for t in tokens))
    say()

    # Bước 2: mạng nơ-ron của bge-m3 đọc các mảnh và cho ra MỘT vector cho cả câu
    say("Bước 2: bge-m3 đổi mỗi câu thành MỘT vector")
    vecs = [np.asarray(embedder.embed_query(s), dtype=float) for s in sentences]
    for s, v in zip(sentences, vecs):
        first = ", ".join(f"{x:+.3f}" for x in v[:6])
        say(f"  {s}")
        say(f"    -> {len(v)} số, 6 số đầu: [{first}, ...]   độ dài vector = {np.linalg.norm(v):.3f}")
    say("  (Độ dài = 1 vì hệ thống chuẩn hoá vector, xem normalize_embeddings=True trong embedder.py)")
    say()

    # Bước 3: so sánh từng cặp bằng cosine = tích vô hướng của hai vector (vì độ dài đã bằng 1)
    say("Bước 3: so sánh hai vector bằng cosine (càng gần 1 càng cùng ý)")
    say("  cosine = a1*b1 + a2*b2 + ... + a1024*b1024   (cộng 1024 số hạng)")
    say("  khoảng cách = 1 - cosine   (ChromaDB dùng số này; càng nhỏ càng gần)")
    table = Table(show_lines=True)
    for col in ("Cặp câu", "Số từ trùng nhau", "Cosine", "Khoảng cách"):
        table.add_column(col)
    pairs = [(0, 1, "Hỏi  vs  Có hiệu lực thi hành"), (0, 2, "Hỏi  vs  Trời nắng đi biển")]
    for i, j, label in pairs:
        cosine = float(np.dot(vecs[i], vecs[j]))
        shared = len(words(sentences[i]) & words(sentences[j]))
        table.add_row(label, str(shared), f"{cosine:.3f}", f"{1 - cosine:.3f}")
    console.print(table)
    say("  Câu 1 và câu 2 gần như KHÔNG trùng từ nào nhưng cosine cao: vector so sánh Ý NGHĨA, không so từng chữ.")
    say()


# --------------------------------------------------------------------------- #
# PHẦN 2: đúng quy trình tìm kiếm của hệ thống
# --------------------------------------------------------------------------- #
def part2(question: str) -> None:
    console.rule("PHẦN 2: tìm đoạn tài liệu gần câu hỏi nhất trong ChromaDB")
    if vector_store.count() == 0:
        say("Database đang rỗng. Hãy chạy `python ingest.py --reset` trước.")
        return
    say(f"Câu hỏi: {question}")
    say(f"Database có {vector_store.count()} đoạn, mỗi đoạn đã có sẵn một vector 1024 số (tạo lúc chạy ingest.py).")
    say()

    qv = np.asarray(embedder.embed_query(question), dtype=float)
    say(f"Bước 1: bge-m3 đổi câu hỏi thành vector {len(qv)} số.")
    say("Bước 2: ChromaDB so vector câu hỏi với vector của từng đoạn, lấy 5 đoạn gần nhất.")
    say("        (hệ thống thật lấy 20 đoạn rồi để reranker chọn lại 5 đoạn)")
    say()

    hits = vector_store.search(qv.tolist(), 5)

    table = Table(show_lines=True)
    for col in ("Hạng", "File", "Trang", "Cosine\n(độ giống)", "Khoảng cách\n(= 1 - cosine)", "Đoạn tài liệu"):
        table.add_column(col)
    for rank, h in enumerate(hits, start=1):
        meta = h["metadata"]
        snippet = h["text"].replace("\n", " ")[:90]
        table.add_row(
            str(rank), str(meta.get("source", "?")), str(meta.get("page", "?")),
            f"{1 - h['distance']:.3f}", f"{h['distance']:.3f}", snippet,
        )
    console.print(table)
    say("Cosine càng lớn (khoảng cách càng nhỏ) thì đoạn càng gần nghĩa với câu hỏi.")
    say(f"Đoạn có khoảng cách lớn hơn MAX_DISTANCE = {config.MAX_DISTANCE} bị loại ngay (config.py).")


if __name__ == "__main__":
    part1()
    part2(sys.argv[1] if len(sys.argv) > 1 else "Khi nào luật bắt đầu áp dụng?")
