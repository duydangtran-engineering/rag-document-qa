"""Truy hồi (retrieval): câu hỏi -> các đoạn tài liệu liên quan nhất, đánh số để trích dẫn.

Quy trình, áp dụng cho từng "ý" của câu hỏi (xem split_question):
  1. viết đầy đủ từ viết tắt        "LĐPCT" -> "LĐPCT (lao động phi chính thức)"
  2. tìm bằng vector + từ khoá      lấy RERANK_CANDIDATES (20) đoạn tốt nhất, trộn bằng RRF, rẻ
  3. xếp hạng lại bằng cross-encoder chấm lại chính xác 20 đoạn đó, giữ những đoạn tốt nhất
Sau đó các ý được gộp lại, lấy thêm các chunk nằm kề hai bên những đoạn mạnh nhất của
mỗi ý, và mọi thứ được xếp lại theo thứ tự đọc.

Đây là file trung tâm của hệ thống tìm kiếm: hàm chính là retrieve().
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from . import config, embedder, lexical, reranker, vector_store
from .query_expansion import expand

# Một câu hỏi có hai ý ("A là gì, và B bao nhiêu?") bị nén vào MỘT vector, vector đó rơi
# vào khoảng giữa hai chủ đề và không gần chủ đề nào. Tách câu hỏi ra rồi embedding từng
# phần riêng thì khắc phục được. Embedding chạy trên GPU của máy nên không tốn thêm
# lượt gọi API nào.
#
# Việc tách được làm THẬN TRỌNG có chủ ý. Không bao giờ tách ở chữ "và" đứng một mình,
# vì "quy hoạch đô thị và nông thôn" là một thuật ngữ pháp lý duy nhất. Chỉ dấu phẩy
# (hoặc chấm phẩy / dấu hỏi) theo sau bởi từ nối mới tính là ranh giới thật.
SPLIT_PATTERN = re.compile(r"(?:[,;]\s*(?:và|còn|đồng thời)\s+|\?\s+|;\s+)", re.IGNORECASE)

MIN_PART_LENGTH = 15  # Mảnh ngắn hơn mức này (ký tự) thì không đủ là một câu hỏi độc lập.
MAX_PARTS = 3         # Tách ra nhiều hơn 3 ý thì coi như tách sai, giữ nguyên câu hỏi.


def split_question(question: str) -> list[str]:
    """Tách câu hỏi nhiều ý thành các câu nhỏ, hoặc trả về nguyên câu nếu không cần tách."""
    parts = [p.strip(" ,;?.") for p in SPLIT_PATTERN.split(question)]
    parts = [p for p in parts if p]

    if len(parts) < 2 or len(parts) > MAX_PARTS:
        return [question.strip()]

    # Nếu có mảnh nào quá ngắn để đứng một mình thì việc tách là sai.
    if any(len(p) < MIN_PART_LENGTH for p in parts):
        return [question.strip()]

    return parts


@dataclass
class RetrievedChunk:
    """Một đoạn tài liệu đã được chọn để gửi cho LLM, kèm thông tin trích dẫn."""
    number: int  # 1, 2, 3... đây chính là số [n] mà model phải ghi khi trích dẫn
    text: str
    source: str     # tên file
    page: int       # số trang
    heading: str    # mục chứa đoạn này
    citation: str   # nhãn trích dẫn hiển thị cho người dùng
    distance: float | None  # None = được kéo vào làm ngữ cảnh kề bên, không phải do khớp câu hỏi
    rerank_score: float | None = None  # None = reranker tắt, hoặc là đoạn kề bên

    @property
    def score(self) -> float | None:
        """Độ tương đồng cosine (= 1 - khoảng cách), dễ đọc hơn khoảng cách."""
        if self.distance is None:
            return None
        return round(1.0 - self.distance, 3)


def _key(hit: dict) -> tuple:
    """Định danh một đoạn = (file nguồn, số thứ tự chunk trong file)."""
    return hit["metadata"].get("source"), hit["metadata"].get("index")


def _rerank_text(hit: dict) -> str:
    """Đưa cho reranker cùng ngữ cảnh tiêu đề mà embedding đã thấy."""
    # Dùng cả đường dẫn mục nếu chunk có (xem Chunk.context_label).
    heading = (hit["metadata"].get("path") if config.HEADING_PATH else None) \
        or hit["metadata"].get("heading") or ""
    return f"{heading}\n{hit['text']}" if heading else hit["text"]


def candidates(query: str, pool: int, hybrid: bool | None = None) -> list[dict]:
    """Danh sách ứng viên rút gọn đưa cho reranker: tìm bằng vector, cộng thêm tìm bằng từ khoá.

    Hai cách tìm hỏng ở những chỗ khác nhau. Tìm vector khớp theo Ý NGHĨA nhưng có thể mờ
    với câu chữ chính xác; BM25 khớp theo TỪ chính xác nhưng không thấy được cách diễn đạt
    khác. Mỗi bên trả về bảng xếp hạng riêng và Reciprocal Rank Fusion (RRF) trộn chúng
    mà không cần so sánh điểm (điểm cosine và điểm BM25 nằm ở hai thang đo khác nhau):

        điểm_trộn(chunk) = 1 / (RRF_K + hạng trong bảng vector)  +  1 / (RRF_K + hạng trong bảng từ khoá)

    Đoạn mà cả hai cách cùng thích sẽ nổi lên đầu; đoạn chỉ một cách tìm thấy vẫn vào được
    danh sách rút gọn, và reranker (đọc câu hỏi và đoạn cùng lúc) quyết định cuối cùng.
    Mỗi kết quả có trường "via": vector / keyword / both (tìm ra bằng cách nào).
    """
    query_vector = embedder.embed_query(query)
    vector_hits = vector_store.search(query_vector, pool)   # bảng xếp hạng theo vector
    for hit in vector_hits:
        hit["via"] = "vector"

    use_hybrid = config.HYBRID_ENABLED if hybrid is None else hybrid
    keyword = lexical.search(query, pool) if use_hybrid else []   # bảng xếp hạng theo từ khoá
    if not keyword:
        return vector_hits   # không bật tìm lai (hoặc từ khoá không ra gì) thì chỉ dùng kết quả vector

    by_id = {h["id"]: h for h in vector_hits}
    # Các đoạn chỉ có trong bảng từ khoá: lấy nội dung của chúng từ database
    missing = [chunk_id for chunk_id, _ in keyword if chunk_id not in by_id]
    for hit in vector_store.get_by_ids(missing, query_vector):
        hit["via"] = "keyword"
        by_id[hit["id"]] = hit

    # Trộn bằng RRF: cộng điểm 1/(K + hạng) từ cả hai bảng xếp hạng
    fused: dict[str, float] = {}
    for rank_, hit in enumerate(vector_hits, start=1):
        fused[hit["id"]] = fused.get(hit["id"], 0.0) + 1.0 / (config.RRF_K + rank_)
    for rank_, (chunk_id, _) in enumerate(keyword, start=1):
        if chunk_id in by_id and by_id[chunk_id]["via"] == "vector":
            by_id[chunk_id]["via"] = "both"   # cả hai cách cùng tìm thấy
        fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (config.RRF_K + rank_)

    order = sorted(fused, key=fused.get, reverse=True)[:pool]
    return [by_id[chunk_id] for chunk_id in order]


def prepare_query(question: str) -> str:
    """Văn bản thực sự được dùng để tìm: câu hỏi đã viết đầy đủ các từ viết tắt."""
    return expand(question) if config.QUERY_EXPANSION else question


def rank(question: str, depth: int | None = None) -> list[dict]:
    """Các ứng viên đã xếp hạng cho MỘT ý: mở rộng -> vector + từ khoá -> rerank.

    Để public (không có dấu gạch dưới) để script đánh giá đo trực tiếp chất lượng xếp hạng.
    Mỗi kết quả là {text, metadata, distance[, rerank_score]}.
    """
    query = prepare_query(question)
    use_rerank = config.RERANK_ENABLED
    # Số ứng viên lấy ra: nếu có rerank thì lấy nhiều (20) để reranker chọn lại, không thì chỉ TOP_K
    pool = max(depth or 0, config.RERANK_CANDIDATES if use_rerank else config.TOP_K)

    hits = candidates(query, pool)
    hits = [h for h in hits if h["distance"] <= config.MAX_DISTANCE]   # bỏ đoạn quá xa câu hỏi

    if use_rerank and hits:
        scores = reranker.score(query, [_rerank_text(h) for h in hits])
        for hit, value in zip(hits, scores):
            hit["rerank_score"] = value
        hits.sort(key=lambda h: h["rerank_score"], reverse=True)   # điểm cao lên đầu
        # Đoạn điểm thấp hơn ngưỡng bị loại; nếu không còn đoạn nào thì câu hỏi bị coi là ngoài tài liệu
        hits = [h for h in hits if h["rerank_score"] >= config.RERANK_MIN_SCORE]

    return hits[:depth] if depth else hits


def retrieve(question: str, top_k: int | None = None) -> list[RetrievedChunk]:
    """Hàm chính của file: từ một câu hỏi, trả về danh sách đoạn tài liệu (đã đánh số [1], [2]...)
    để đưa cho LLM. Danh sách rỗng nghĩa là không tìm thấy gì liên quan."""
    top_k = top_k or config.TOP_K
    parts = split_question(question) if config.SPLIT_QUESTIONS else [question.strip()]
    # Một ý thì giữ top_k đoạn. Nhiều ý chia nhau ngân sách 2 * top_k, nên câu hỏi hai ý
    # được top_k đoạn CHO MỖI ý.
    per_part = top_k if len(parts) == 1 else max(3, (2 * top_k) // len(parts))

    selected: list[dict] = []   # các đoạn được chọn
    anchors: list[dict] = []    # các đoạn "mỏ neo" để lấy thêm chunk kề bên
    seen: set[tuple] = set()
    for part in parts:
        part_hits = rank(part)[:per_part]
        # Chunk kề bên được thêm quanh những đoạn tốt nhất của TỪNG ý. Nếu lấy mỏ neo
        # từ danh sách đã gộp thì một ý có thể chiếm hết mỏ neo, và đáp án của ý kia
        # (bị cắt ngang ranh giới chunk) không bao giờ được kéo vào.
        anchors.extend(part_hits[: config.NEIGHBOR_ANCHORS])
        for hit in part_hits:
            if _key(hit) not in seen:  # Một đoạn phục vụ hai ý chỉ giữ một lần.
                seen.add(_key(hit))
                selected.append(hit)

    kept = _with_neighbours(selected, anchors)

    # Đóng gói thành RetrievedChunk, đánh số từ 1
    results: list[RetrievedChunk] = []
    for hit in kept:
        meta = hit["metadata"]
        results.append(
            RetrievedChunk(
                number=len(results) + 1,
                text=hit["text"],
                source=str(meta.get("source", "?")),
                page=int(meta.get("page", 0)),
                heading=str(meta.get("heading", "")),
                citation=str(meta.get("citation", "")),
                distance=float(hit["distance"]) if hit["distance"] is not None else None,
                rerank_score=hit.get("rerank_score"),
            )
        )
    return results


def _with_neighbours(hits: list[dict], anchors: list[dict]) -> list[dict]:
    """Thêm các chunk nằm kề hai bên những đoạn mỏ neo, rồi xếp theo thứ tự đọc.

    Sửa một lỗi có thật: danh sách "Các loại quy hoạch ... gồm a) ... b) ..."
    bị ranh giới chunk cắt đôi, nên model chỉ đọc nửa đầu đã tự tin trả lời "02 loại"
    trong khi luật nêu tới năm loại.
    """
    if config.NEIGHBOR_WINDOW <= 0 or not hits:
        return hits

    seen = {_key(h) for h in hits}
    extra: list[dict] = []   # các chunk kề bên được thêm

    for hit in anchors:
        source, index = _key(hit)
        if source is None or index is None:
            continue
        for step in range(1, config.NEIGHBOR_WINDOW + 1):
            for neighbour_index in (index - step, index + step):   # chunk ngay trước và ngay sau
                key = (source, neighbour_index)
                if neighbour_index < 0 or key in seen:
                    continue
                neighbour = vector_store.get_by_index(source, neighbour_index)
                if neighbour:
                    seen.add(key)
                    extra.append(neighbour)

    merged = hits + extra
    # Xếp theo thứ tự đọc, không phải theo điểm: các chunk của cùng một tài liệu phải nối
    # tiếp nhau theo vị trí, nếu không thì câu bị cắt đôi vẫn đọc ngược.
    best_rank: dict = {}
    for position, hit in enumerate(merged):
        best_rank.setdefault(hit["metadata"].get("source"), position)

    merged.sort(key=lambda h: (best_rank[h["metadata"].get("source")],
                               h["metadata"].get("index", 0)))
    return merged


def build_context(chunks: list[RetrievedChunk]) -> str:
    """Định dạng các đoạn đúng như cách model sẽ nhìn thấy: "[n] Nguồn: ..." rồi nội dung."""
    blocks = []
    for chunk in chunks:
        blocks.append(
            f"[{chunk.number}] Nguồn: {chunk.citation}\n{chunk.text}"
        )
    return "\n\n---\n\n".join(blocks)
