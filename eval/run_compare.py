"""So sánh các cấu hình RAG trên CÙNG bộ câu hỏi — thay MỘT yếu tố mỗi bước.

Chạy từ thư mục gốc project (đã activate .venv). Script tự nạp tài liệu riêng cho từng cấu hình vào
storage/experiments/, KHÔNG đụng storage/chroma, nên không cần chạy ingest.py trước:

    python eval/run_compare.py                      # chạy cả 7 cấu hình (~15-30 phút trên RTX 3060)
    python eval/run_compare.py --only b0_coban,b3_hientai
    python eval/run_compare.py --report-only        # chỉ dựng lại bảng từ kết quả đã có
    python eval/run_compare.py --reingest           # ép nạp lại mọi kho thử nghiệm

Các cấu hình
    b0_coban        RAG cơ bản: PDF thô, cắt cố định 800/150, chỉ vector, không rerank, không chunk liền kề
    b1_lamsach      + làm sạch PDF (bỏ header/footer, mục lục, bảng -> Markdown) + cắt theo cấu trúc, gắn đường dẫn mục
    b2_truyvan      + xử lý câu hỏi (mở rộng viết tắt, tách câu nhiều ý) + lấy thêm chunk liền kề
    b3_hientai      + reranker bge-reranker-v2-m3            <- hệ thống hiện tại
    b4_hybrid       + tìm thêm bằng từ khoá (BM25) trộn với vector trước khi rerank
    e5_b2_norerank  như b2 nhưng embedding = multilingual-e5-large   (so với b2: chỉ đổi bi-encoder)
    e5_b3           như b3 nhưng embedding = multilingual-e5-large   (so với b3)

Mỗi cấu hình chạy trong một tiến trình con riêng (giải phóng VRAM giữa các lần) và dùng
RAG_STORE_DIR riêng. b1/b2/b3 dùng chung một kho vì chỉ khác phía truy vấn; e5_* dùng chung một kho.
Kết quả: eval/results/compare/<tên>.json và eval/results/compare_<ngày>.md / .json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = Path(__file__).resolve().parent
OUT_DIR = EVAL_DIR / "results" / "compare"
STORE_ROOT = ROOT / "storage" / "experiments"

E5 = "intfloat/multilingual-e5-large"
E5_ENV = {"EMBEDDING_MODEL": E5, "EMBED_QUERY_PREFIX": "query: ", "EMBED_DOC_PREFIX": "passage: "}

# Phía nạp tài liệu (quyết định nội dung kho) — dùng chung giữa các cấu hình cùng `store`.
INGEST_BASIC = {"CLEAN_LOADER": "0", "CHUNK_MODE": "fixed", "HEADING_PATH": "0"}
INGEST_SMART = {"CLEAN_LOADER": "1", "CHUNK_MODE": "smart", "HEADING_PATH": "1"}
# Phía truy vấn.
Q_BASIC = {"QUERY_EXPANSION": "0", "SPLIT_QUESTIONS": "0", "NEIGHBOR_WINDOW": "0",
           "RERANK_ENABLED": "0", "HYBRID_ENABLED": "0"}
Q_PROCESSED = {**Q_BASIC, "QUERY_EXPANSION": "1", "SPLIT_QUESTIONS": "1", "NEIGHBOR_WINDOW": "1"}
Q_FULL = {**Q_PROCESSED, "RERANK_ENABLED": "1"}
Q_HYBRID = {**Q_FULL, "HYBRID_ENABLED": "1"}

CONFIGS: dict[str, dict] = {
    "b0_coban": {
        "label": "B0 RAG cơ bản", "store": "basic_bge",
        "ingest": INGEST_BASIC, "query": Q_BASIC,
        "desc": "PDF thô · cắt cố định 800/150 · chỉ vector · không rerank · bge-m3"},
    "b1_lamsach": {
        "label": "B1 + làm sạch & cắt theo cấu trúc", "store": "smart_bge",
        "ingest": INGEST_SMART, "query": Q_BASIC,
        "desc": "B0 + bỏ header/footer/mục lục, bảng -> Markdown, cắt theo mục, gắn đường dẫn mục"},
    "b2_truyvan": {
        "label": "B2 + xử lý câu hỏi & chunk liền kề", "store": "smart_bge",
        "ingest": INGEST_SMART, "query": Q_PROCESSED,
        "desc": "B1 + mở rộng viết tắt, tách câu nhiều ý, lấy thêm chunk kề (chưa rerank)"},
    "b3_hientai": {
        "label": "B3 + reranker (hệ thống hiện tại)", "store": "smart_bge",
        "ingest": INGEST_SMART, "query": Q_FULL,
        "desc": "B2 + bge-reranker-v2-m3 chấm lại top-20, ngưỡng từ chối theo .env"},
    "b4_hybrid": {
        "label": "B4 + tìm từ khoá BM25 (hybrid)", "store": "smart_bge",
        "ingest": INGEST_SMART, "query": Q_HYBRID,
        "desc": "B3 + BM25 trộn với vector bằng RRF trước khi rerank (giúp câu có số liệu, tên riêng)"},
    "e5_b2_norerank": {
        "label": "E5-B2 (e5, chưa rerank)", "store": "smart_e5",
        "ingest": {**INGEST_SMART, **E5_ENV}, "query": {**Q_PROCESSED, **E5_ENV},
        "desc": "Giống B2 nhưng embedding multilingual-e5-large"},
    "e5_b3": {
        "label": "E5-B3 (e5 + reranker)", "store": "smart_e5",
        "ingest": {**INGEST_SMART, **E5_ENV}, "query": {**Q_FULL, **E5_ENV},
        "desc": "Giống B3 nhưng embedding multilingual-e5-large"},
}


def child_env(cfg: dict, part: str) -> dict:
    env = dict(os.environ)
    env["RAG_STORE_DIR"] = str(STORE_ROOT / cfg["store"])
    env["PYTHONIOENCODING"] = "utf-8"
    env.update(cfg[part])
    return env


def _code_version() -> str:
    """Dấu vân tay của code đọc PDF / cắt chunk: sửa loader.py hay chunker.py thì kho cũ
    không còn đúng nữa và phải nạp lại, kể cả khi cấu hình .env không đổi."""
    digest = hashlib.sha1()
    for name in ("loader.py", "chunker.py"):
        digest.update((ROOT / "src" / name).read_bytes())
    return digest.hexdigest()[:12]


def ensure_store(cfg: dict, force: bool) -> float | None:
    """Nạp tài liệu vào kho của cấu hình nếu chưa có. Trả về số giây đã nạp (None = dùng lại kho cũ)."""
    store = STORE_ROOT / cfg["store"]
    marker = store / ".ingested.json"
    signature = json.dumps({**cfg["ingest"], "code": _code_version()}, sort_keys=True)
    if not force and marker.exists() and marker.read_text(encoding="utf-8") == signature:
        print(f"  kho '{cfg['store']}' đã nạp sẵn -> dùng lại")
        return None
    store.mkdir(parents=True, exist_ok=True)
    print(f"  nạp tài liệu vào kho '{cfg['store']}' ...")
    t0 = time.perf_counter()
    subprocess.run([sys.executable, "ingest.py", "--reset"], cwd=ROOT,
                   env=child_env(cfg, "ingest"), check=True)
    seconds = time.perf_counter() - t0
    marker.write_text(signature, encoding="utf-8")
    (store / ".ingest_seconds").write_text(f"{seconds:.1f}", encoding="utf-8")
    return seconds


def run_one(name: str, cfg: dict, args) -> bool:
    print(f"\n=== {name}: {cfg['desc']} ===")
    try:
        ensure_store(cfg, args.reingest)
        out = OUT_DIR / f"{name}.json"
        cmd = [sys.executable, "eval/eval_retrieval.py", "--json-out", str(out), "--tag", name,
               "--set", args.set]
        if args.k:
            cmd += ["--k", str(args.k)]
        subprocess.run(cmd, cwd=ROOT, env=child_env(cfg, "query"), check=True)
        return True
    except subprocess.CalledProcessError as exc:
        print(f"  !! {name} lỗi (mã {exc.returncode}) — bỏ qua cấu hình này, các cấu hình khác vẫn chạy.")
        return False


# ---------------------------------------------------------------------------
# Báo cáo
# ---------------------------------------------------------------------------

def load_result(name: str) -> dict | None:
    path = OUT_DIR / f"{name}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def metrics(res: dict) -> dict:
    s, rows = res["summary"], res["rows"]
    k = res["config"]["TOP_K"]
    scored = [r for r in rows if "rank" in r]
    oos = [r for r in rows if r["type"] == "oos"]
    in_scope = [r for r in rows if r["type"] != "oos"]
    n = len(scored)
    out = {
        "n": n, "k": k,
        "hit1": s["hit1"], "hit3": s["hit3"], "hitk": s[f"hit{k}"], "mrr": s["mrr"],
        "ctx": s["ctx_hit"], "avg_ms": s.get("avg_ms"), "vram_mb": s.get("vram_mb"),
        "chunks": s.get("n_chunks") or res["config"].get("chunks"),
        "vec_hitk": s["vector_only"][f"hit{k}"],
        "oos_blocked": sum(1 for r in oos if r["n_context"] == 0), "oos_n": len(oos),
        "false_block": sum(1 for r in in_scope if r["n_context"] == 0), "in_n": len(in_scope),
        "avg_ctx": sum(r["n_context"] for r in rows) / len(rows) if rows else 0,
    }
    by_type, by_src = {}, {}
    for r in scored:
        for key, bucket in ((r["type"], by_type), (r.get("source") or "-", by_src)):
            b = bucket.setdefault(key, [0, 0, 0])  # n, hit@k, ctx
            b[0] += 1
            b[1] += 1 if r["rank"] and r["rank"] <= k else 0
            b[2] += 1 if r["ctx_hit"] else 0
    out["by_type"], out["by_src"] = by_type, by_src
    return out


def pct(a, b) -> str:
    return f"{a}/{b} ({a / b:.0%})" if b else "-"


def table(names: list[str], ms: dict[str, dict], cfgs: dict) -> list[str]:
    if not names:
        return ["_(chưa có kết quả)_"]
    k = ms[names[0]]["k"]
    lines = [f"| Cấu hình | Số chunk | Hit@1 | Hit@3 | Hit@{k} | MRR | Gold trong ngữ cảnh | Chunk gửi LLM (TB) | Truy hồi (ms) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for nm in names:
        m = ms[nm]
        lines.append(f"| {cfgs[nm]['label']} | {m['chunks']} | {pct(m['hit1'], m['n'])} | {pct(m['hit3'], m['n'])} | "
                     f"{pct(m['hitk'], m['n'])} | {m['mrr']:.3f} | {pct(m['ctx'], m['n'])} | "
                     f"{m['avg_ctx']:.1f} | {m['avg_ms'] if m['avg_ms'] is not None else '-'} |")
    return lines


def build_report(only: list[str], set_path: str) -> tuple[str, dict]:
    ms: dict[str, dict] = {}
    for nm in CONFIGS:
        res = load_result(nm)
        if res:
            ms[nm] = metrics(res)
    have = lambda seq: [x for x in seq if x in ms]  # noqa: E731
    L: list[str] = []
    n = next(iter(ms.values()))["n"] if ms else 0
    L += [f"# So sánh các cấu hình RAG — {datetime.now():%d/%m/%Y %H:%M}", "",
          f"Bộ câu hỏi: `{Path(set_path).name}` — {n} câu có đáp án chuẩn (+ câu ngoài tài liệu). "
          "Mỗi bước chỉ đổi MỘT yếu tố, cùng bộ câu hỏi, cùng bộ tài liệu.", "",
          "**Cách đọc:** *Hit@k* = đoạn chứa đáp án nằm trong k đoạn xếp đầu; *MRR* = trung bình 1/hạng của đoạn đúng; "
          "*Gold trong ngữ cảnh* = đáp án có nằm trong phần chữ thật sự gửi cho LLM (sau khi lấy thêm đoạn kề) — "
          "chỉ số quan trọng nhất, vì LLM không thể trả lời đúng điều nó không được thấy.", ""]

    L += ["## 1. Từ RAG cơ bản đến hệ thống hiện tại", ""]
    L += table(have(["b0_coban", "b1_lamsach", "b2_truyvan", "b3_hientai", "b4_hybrid"]), ms, CONFIGS)
    L += ["", "Mô tả từng bước:", ""]
    for nm in have(["b0_coban", "b1_lamsach", "b2_truyvan", "b3_hientai", "b4_hybrid"]):
        L.append(f"- **{CONFIGS[nm]['label']}** — {CONFIGS[nm]['desc']}")
    L.append("")

    ladder = have(["b0_coban", "b1_lamsach", "b2_truyvan", "b3_hientai", "b4_hybrid"])
    if len(ladder) >= 2:
        L += ["Mức tăng của từng bước (Gold trong ngữ cảnh / Hit@k):", ""]
        for a, b in zip(ladder, ladder[1:]):
            L.append(f"- {CONFIGS[a]['label']} → {CONFIGS[b]['label']}: "
                     f"ngữ cảnh {ms[b]['ctx'] - ms[a]['ctx']:+d} câu, Hit@{ms[a]['k']} {ms[b]['hitk'] - ms[a]['hitk']:+d} câu, "
                     f"MRR {ms[b]['mrr'] - ms[a]['mrr']:+.3f}")
        L.append("")

    L += ["## 2. Bi-encoder: bge-m3 và multilingual-e5-large", ""]
    L += ["Lý do chọn hai model này để so: cùng dựa trên XLM-RoBERTa large (~560M tham số, 1024 chiều), cùng đa ngôn ngữ, "
          "đều phổ biến cho tiếng Việt, nên khác biệt đo được chủ yếu đến từ cách huấn luyện chứ không phải kích thước. "
          "Khác nhau: độ dài tối đa 8192 token (bge-m3) so với 512 (e5); e5 bắt buộc thêm tiền tố `query: ` / `passage: `. "
          "Chunk 800 ký tự (~250 token) nằm trong giới hạn 512 nên e5 không bị cắt.", ""]
    L += table(have(["b2_truyvan", "e5_b2_norerank", "b3_hientai", "e5_b3"]), ms, CONFIGS)
    L += [""]
    if "b2_truyvan" in ms and "e5_b2_norerank" in ms:
        a, b = ms["b2_truyvan"], ms["e5_b2_norerank"]
        L.append(f"Chỉ vector, chưa rerank (cặp B2 so với E5-B2): bge-m3 Hit@{a['k']} {a['hitk']}/{a['n']}, "
                 f"MRR {a['mrr']:.3f}; e5 Hit@{b['k']} {b['hitk']}/{b['n']}, MRR {b['mrr']:.3f}.")
    if "b3_hientai" in ms and "e5_b3" in ms:
        a, b = ms["b3_hientai"], ms["e5_b3"]
        L.append(f"Khi có reranker (cặp B3 so với E5-B3): bge-m3 Hit@{a['k']} {a['hitk']}/{a['n']}, "
                 f"MRR {a['mrr']:.3f}; e5 Hit@{b['k']} {b['hitk']}/{b['n']}, MRR {b['mrr']:.3f}.")
    L.append("")

    L += ["## 3. Có và không có reranker", ""]
    L += table(have(["b2_truyvan", "b3_hientai", "e5_b2_norerank", "e5_b3"]), ms, CONFIGS)
    L += [""]
    L += ["Khả năng chặn câu ngoài tài liệu trước khi tốn một lượt gọi LLM "
          "(reranker có ngưỡng điểm; không rerank thì không có cơ chế chặn nào ngoài MAX_DISTANCE):", "",
          "| Cấu hình | Câu ngoài tài liệu bị chặn | Câu trong tài liệu bị chặn nhầm |", "|---|---:|---:|"]
    for nm in have(["b2_truyvan", "b3_hientai", "e5_b2_norerank", "e5_b3"]):
        m = ms[nm]
        L.append(f"| {CONFIGS[nm]['label']} | {pct(m['oos_blocked'], m['oos_n'])} | {pct(m['false_block'], m['in_n'])} |")
    L += ["", "Ngưỡng RERANK_MIN_SCORE hiện chỉnh cho bge-reranker; nếu bộ tài liệu đổi, chạy "
          "`python eval/eval_retrieval.py` và xem mục 'Ngưỡng từ chối' để chọn lại.", ""]

    L += ["## 4. Chi tiết theo loại câu hỏi và theo tài liệu (Hit@k / gold trong ngữ cảnh)", ""]
    shown = have(["b0_coban", "b1_lamsach", "b2_truyvan", "b3_hientai", "b4_hybrid", "e5_b2_norerank", "e5_b3"])
    for title, key in (("Theo loại câu hỏi", "by_type"), ("Theo tài liệu", "by_src")):
        keys = sorted({x for nm in shown for x in ms[nm][key]})
        if not keys:
            continue
        L += [f"**{title}**", "", "| " + " | ".join(["Cấu hình"] + keys) + " |",
              "|---|" + "---:|" * len(keys)]
        for nm in shown:
            cells = []
            for x in keys:
                b = ms[nm][key].get(x)
                cells.append(f"{b[1]}/{b[0]} · {b[2]}/{b[0]}" if b else "-")
            L.append(f"| {CONFIGS[nm]['label']} | " + " | ".join(cells) + " |")
        L.append("")

    L += ["## 5. Tài nguyên", "",
          "| Cấu hình | VRAM đỉnh khi truy vấn (MB) | Thời gian nạp tài liệu (s) |", "|---|---:|---:|"]
    for nm in shown:
        sec = STORE_ROOT / CONFIGS[nm]["store"] / ".ingest_seconds"
        L.append(f"| {CONFIGS[nm]['label']} | {ms[nm]['vram_mb'] if ms[nm]['vram_mb'] is not None else '-'} | "
                 f"{sec.read_text().strip() if sec.exists() else '-'} |")
    L += ["", "VRAM đo trong tiến trình truy vấn (embedding + reranker nếu bật). Thời gian nạp là của kho dùng chung "
          "(B1/B2/B3 chung một kho, E5-B2/E5-B3 chung một kho).", ""]

    L += ["## 6. Gemini API và Ollama (model chạy cục bộ)", "",
          "Phần này đo CÂU TRẢ LỜI chứ không đo truy hồi, nên chạy riêng trên hệ thống hiện tại (B3):", "",
          "```", "python eval/eval_answers.py --provider gemini --limit 100",
          "python eval/eval_answers.py --provider ollama --ollama-model qwen2.5:7b --limit 100",
          "python eval/eval_answers.py --provider ollama --ollama-model llama3.1:8b --limit 100",
          "python eval/eval_answers.py --compare", "```", "",
          "Tự động chỉ chấm thô bằng từ khoá; số đưa vào báo cáo phải lấy từ file "
          "`eval/results/answers_review_<model>.csv` sau khi chấm tay (đúng / thiếu / sai / bịa).", "",
          "## 7. Lưu ý khi diễn giải", "",
          "- Bộ câu hỏi nhỏ: chênh 1–2 câu là nhiễu, không phải kết luận. Chỉ nên nói về chênh lệch lớn hơn thế.",
          "- Đáp án chuẩn (gold) do người soạn, phải đối chiếu với PDF gốc trước khi đưa số vào báo cáo.",
          "- Với B0, PDF thô có thể làm gold (cụm chữ chép từ bản làm sạch) không khớp vì nhiễu chèn giữa câu; "
          "đó là một phần cái giá thật của việc không làm sạch, nhưng cần nói rõ khi trình bày.",
          "- Kết quả giai đoạn 1 (3 tài liệu cũ, Hit@5 41/43) nằm ở `eval/results/giai_doan_1/`, "
          "không so trực tiếp với bảng này vì bộ tài liệu và câu hỏi đã đổi.", ""]
    return "\n".join(L), ms


def main() -> None:
    parser = argparse.ArgumentParser(description="So sánh các cấu hình RAG")
    parser.add_argument("--only", default="", help="danh sách tên cấu hình, cách nhau dấu phẩy")
    parser.add_argument("--set", default=str(EVAL_DIR / "eval_set.json"))
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--reingest", action="store_true", help="nạp lại mọi kho thử nghiệm")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()

    names = [x.strip() for x in args.only.split(",") if x.strip()] or list(CONFIGS)
    unknown = [x for x in names if x not in CONFIGS]
    if unknown:
        sys.exit(f"Không có cấu hình: {unknown}. Hợp lệ: {list(CONFIGS)}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not args.report_only:
        t0 = time.perf_counter()
        failed = [nm for nm in names if not run_one(nm, CONFIGS[nm], args)]
        print(f"\nXong sau {(time.perf_counter() - t0) / 60:.1f} phút."
              + (f" Lỗi: {failed}" if failed else ""))

    text, ms = build_report(names, args.set)
    stamp = f"{datetime.now():%Y%m%d}"
    md = EVAL_DIR / "results" / f"compare_{stamp}.md"
    md.write_text(text, encoding="utf-8")
    (EVAL_DIR / "results" / f"compare_{stamp}.json").write_text(
        json.dumps(ms, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nĐã ghi bảng so sánh: {md.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
