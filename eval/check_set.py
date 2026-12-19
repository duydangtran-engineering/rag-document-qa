"""Kiểm tra bộ câu hỏi (eval_set.json) khớp với tài liệu ĐÃ NẠP — không cần GPU, không gọi API.

    python eval/check_set.py                       # kiểm tra theo kho mặc định (storage/chroma)
    RAG_STORE_DIR=storage/experiments/smart_bge python eval/check_set.py   (PowerShell: $env:RAG_STORE_DIR=...)

Với mỗi câu có gold, báo:
  - THIẾU     : một nhóm gold không xuất hiện ở bất kỳ chunk nào của file nguồn
                (gõ sai, PDF đọc ra khác, hoặc gold bị cắt ngang ranh giới chunk) -> sửa câu đó;
  - MƠ HỒ     : cụm gold xuất hiện ở > 3 chunk (không phân biệt được chunk đúng) -> chọn cụm riêng hơn;
  - KHÔNG CÙNG CHUNK : các nhóm gold của câu nằm ở những chunk khác nhau (bình thường với câu 'multi',
                đáng xem lại với câu thường);
  - nguồn không tồn tại trong kho, id trùng, câu oos có gold.
Thoát với mã 1 nếu có lỗi THIẾU / nguồn / id trùng, để chạy được trong script kiểm tra tự động.
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config, vector_store  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parent


def norm(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower()
    return re.sub(r"\s+", " ", text).strip()


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else EVAL_DIR / "eval_set.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    questions = data["questions"] if isinstance(data, dict) else data

    chunks = vector_store.all_chunks()
    if not chunks:
        print(f"Kho rỗng ({config.CHROMA_DIR}). Chạy `python ingest.py --reset` trước.")
        return 1
    by_source: dict[str, list[str]] = {}
    for c in chunks:
        by_source.setdefault(c["metadata"].get("source", "?"), []).append(norm(c["text"]))
    print(f"Kho: {config.CHROMA_DIR} — {len(chunks)} chunk, {len(by_source)} file: "
          + ", ".join(f"{s} ({len(v)})" for s, v in sorted(by_source.items())))

    errors = warnings = 0
    seen: set[str] = set()
    counts: dict[str, int] = {}
    for q in questions:
        qid, src = q["id"], q.get("source")
        counts[src or "(không nguồn)"] = counts.get(src or "(không nguồn)", 0) + 1
        if qid in seen:
            print(f"[{qid}] LỖI: id trùng")
            errors += 1
        seen.add(qid)
        gold = q.get("gold") or []
        if q.get("type") == "oos":
            if gold or src:
                print(f"[{qid}] CẢNH BÁO: câu oos không nên có gold/source")
                warnings += 1
            continue
        if src and src not in by_source:
            print(f"[{qid}] LỖI: nguồn '{src}' không có trong kho")
            errors += 1
            continue
        if not gold:
            continue  # câu tóm tắt: không chấm truy hồi
        pool = by_source.get(src) if src else [t for v in by_source.values() for t in v]
        sets = []
        for gi, group in enumerate(gold):
            hits = {i for i, t in enumerate(pool) if any(norm(a) in t for a in group)}
            sets.append(hits)
            if not hits:
                print(f"[{qid}] THIẾU nhóm {gi + 1}: {group[0][:70]!r}")
                errors += 1
            elif len(hits) > 3:
                print(f"[{qid}] MƠ HỒ nhóm {gi + 1}: {len(hits)} chunk chứa {group[0][:50]!r}")
                warnings += 1
        if all(sets) and len(sets) > 1 and not set.intersection(*sets) and q.get("type") != "multi":
            print(f"[{qid}] lưu ý: các nhóm gold nằm ở chunk khác nhau (câu {q.get('type')})")
            warnings += 1

    print("\nSố câu theo nguồn: " + ", ".join(f"{s}: {n}" for s, n in sorted(counts.items())))
    print(f"Tổng {len(questions)} câu | {errors} lỗi | {warnings} cảnh báo")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
