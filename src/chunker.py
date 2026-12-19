"""Cắt chữ của từng trang thành các chunk gối đầu nhau, vẫn giữ thông tin để trích dẫn.

(Chunk = một đoạn tài liệu ~800 ký tự, là đơn vị nhỏ nhất mà hệ thống tìm kiếm và gửi cho LLM.)

Vì sao phải gối đầu (overlap): câu trả lời thường nằm vắt qua ranh giới hai chunk.
Lặp lại ~150 ký tự giữa hai chunk kề nhau thì hiếm khi cắt đôi một đáp án.

Vì sao cần ĐƯỜNG DẪN mục (heading path): một chunk nằm sâu trong
"II. THỰC TRẠNG > 1. THAM GIA BHXH BẮT BUỘC" thì tự nó không nói gì về chuyện đó. Gắn cả
đường dẫn vào trước đoạn chữ khi embedding giúp vector (và reranker) có được ngữ cảnh
mà một người đọc sẽ có.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from . import config
from .loader import PageBlock, parse_heading

# Chỗ có thể ngắt câu: sau dấu . ! ? ; : rồi đến khoảng trắng
SENTENCE_PATTERN = re.compile(r"(?<=[.!?;:])\s+")

TITLE_MAX = 90   # độ dài tối đa của MỘT tiêu đề trong đường dẫn
PATH_MAX = 300   # độ dài tối đa của cả đường dẫn


@dataclass
class Chunk:
    """Một chunk: đoạn chữ + thông tin nguồn (file, trang, mục) để trích dẫn."""
    text: str
    source: str   # tên file PDF
    page: int     # số trang trong file
    index: int    # số thứ tự chunk trong file (dùng để lấy chunk kề bên)
    heading: str = ""   # tiêu đề sâu nhất: cái hiển thị trong trích dẫn
    path: str = ""      # cả chuỗi tiêu đề: cái mà embedding nhìn thấy
    id: str = field(default="")

    def __post_init__(self) -> None:
        if not self.id:
            self.refresh_id()

    def refresh_id(self) -> None:
        """Tính lại id (băm SHA-1 từ nguồn + trang + số thứ tự + đầu đoạn chữ)."""
        raw = f"{self.source}|{self.page}|{self.index}|{self.text[:80]}"
        self.id = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]

    @property
    def citation_label(self) -> str:
        """Nhãn trích dẫn hiển thị cho người dùng, ví dụ "file.pdf – trang 12 – Điều 5"."""
        parts = [self.source, f"trang {self.page}"]
        if self.heading:
            parts.append(self.heading)
        return " – ".join(parts)

    @property
    def context_label(self) -> str:
        """Tiêu đề được đặt trước chunk khi embedding / rerank."""
        if config.HEADING_PATH and self.path:
            return self.path
        return self.heading

    @property
    def embedding_text(self) -> str:
        """Văn bản thực sự gửi cho model embedding.

        Tiêu đề được ghép vào phía trước để số Điều trở thành một phần của vector.
        Nếu không, hệ thống "mù" đúng cái nhãn mà nó hiển thị: câu hỏi như
        "Khoản 4 Điều 3 quy định gì" sẽ không có gì để khớp, vì phần thân chunk nói về
        phí mà không hề nhắc nó thuộc điều nào.
        Đây là kỹ thuật "contextual chunk header" (tiêu đề ngữ cảnh cho chunk).
        """
        label = self.context_label
        if not label:
            return self.text
        return f"{label}\n\n{self.text}"

    def metadata(self) -> dict:
        """Thông tin đi kèm chunk khi lưu vào ChromaDB."""
        return {
            "source": self.source,
            "page": self.page,
            "index": self.index,
            "heading": self.heading,
            "path": self.path,
            "citation": self.citation_label,
        }


# --------------------------------------------------------------------------- #
# Chia nhỏ văn bản
# --------------------------------------------------------------------------- #

def _is_table(paragraph: str) -> bool:
    """Đoạn này có phải bảng Markdown không (dòng đầu "| ..." và dòng hai "| ---")."""
    lines = paragraph.split("\n", 2)
    return len(lines) == 3 and lines[0].startswith("| ") and lines[1].startswith("| ---")


def _split_table(table: str, size: int) -> list[str]:
    """Cắt bảng dài thành từng nhóm dòng, lặp lại dòng tiêu đề cột ở mỗi mảnh
    (để chunk nào cũng biết cột nào là cột nào)."""
    if len(table) <= size:
        return [table]
    lines = table.split("\n")
    head, rows = lines[:2], lines[2:]   # head = dòng tiêu đề + dòng gạch "---"
    pieces: list[str] = []
    current = list(head)
    for row in rows:
        if len(current) > 2 and len("\n".join(current + [row])) > size:
            pieces.append("\n".join(current))   # mảnh đầy rồi, chốt lại
            current = list(head)                # mảnh mới bắt đầu bằng tiêu đề cột
        current.append(row)
    if len(current) > 2:
        pieces.append("\n".join(current))
    return pieces


def _split_long_paragraph(paragraph: str, size: int) -> list[str]:
    """Đoạn văn dài hơn một chunk thì được cắt tại ranh giới câu."""
    pieces: list[str] = []
    current = ""
    for sentence in SENTENCE_PATTERN.split(paragraph):
        if not sentence:
            continue
        if len(current) + len(sentence) + 1 <= size:
            current = f"{current} {sentence}".strip()   # còn chỗ thì nối thêm câu
        else:
            if current:
                pieces.append(current)
            # Một câu đơn lẻ dài hơn cả chunk: đành cắt cứng.
            while len(sentence) > size:
                pieces.append(sentence[:size])
                sentence = sentence[size:]
            current = sentence
    if current:
        pieces.append(current)
    return pieces


def _tail(text: str, overlap: int) -> str:
    """`overlap` ký tự cuối của đoạn, bắt đầu từ ranh giới từ (không bao giờ cắt giữa từ).
    Đây là phần "gối đầu" được mang sang chunk kế tiếp."""
    if overlap <= 0 or len(text) <= overlap:
        return text if overlap > 0 else ""
    tail = text[-overlap:]
    space = tail.find(" ")
    return tail[space + 1:] if 0 <= space < len(tail) - 1 else tail


# --------------------------------------------------------------------------- #
# Tiêu đề: dùng một ngăn xếp (stack) để chunk biết toàn bộ đường dẫn mục của nó
# --------------------------------------------------------------------------- #

# Stack = danh sách các (cấp, tiêu đề), ví dụ [(1, "PHẦN II"), (2, "II. THỰC TRẠNG")]
Stack = list[tuple[int, str]]


def _in_article(stack: "Stack") -> bool:
    """Đang ở trong một "Điều" thì "1." là bắt đầu một khoản, không phải một mục con."""
    return any(re.match(r"(Điều|ĐIỀU)\s*\d", title) for _, title in stack)


def _heading_of(unit: str, in_article: bool = False) -> tuple[int, str] | None:
    """(cấp, tiêu đề) của tiêu đề mà đoạn này mở ra, hoặc None nếu không phải tiêu đề.

    Loader đã tách mỗi tiêu đề ra thành một đoạn riêng, nên một đoạn được nhận là tiêu đề
    vì NÓ LÀ tiêu đề — chứ không phải vì bên trong một đoạn thân bài dài có chứa
    cụm từ nào đó trông giống tiêu đề.
    """
    parsed = parse_heading(unit, paragraph=not in_article)
    if parsed:
        return parsed[0], parsed[1][:120]
    return None


def _push(stack: Stack, level: int, title: str) -> None:
    """Đưa một tiêu đề mới vào ngăn xếp: bỏ các tiêu đề cùng cấp hoặc sâu hơn trước đó
    (ví dụ gặp "2." thì bỏ "1." cũ), rồi thêm tiêu đề mới."""
    while stack and stack[-1][0] >= level:
        stack.pop()
    stack.append((level, title))


def _label(stack: Stack) -> tuple[str, str]:
    """(tiêu đề sâu nhất, đường dẫn đầy đủ) của các tiêu đề đang có hiệu lực."""
    if not stack:
        return "", ""
    titles = [t if len(t) <= TITLE_MAX else t[:TITLE_MAX].rstrip() + "…" for _, t in stack]
    path = " > ".join(titles)
    while len(path) > PATH_MAX and len(titles) > 1:  # quá dài thì bỏ bớt phần đầu, giữ phần sâu nhất
        titles.pop(0)
        path = "… > " + " > ".join(titles)
    return stack[-1][1], path


# --------------------------------------------------------------------------- #
# Cắt chunk
# --------------------------------------------------------------------------- #

def chunk_block(block: PageBlock, size: int, overlap: int, start_index: int,
                inherited: Stack | None = None) -> tuple[list[Chunk], Stack]:
    """Biến một trang thành các chunk. Trả về các chunk và ngăn xếp tiêu đề đang có hiệu
    lực ở cuối trang, để trang kế tiếp thừa hưởng nó (một Điều thường kéo dài qua
    nhiều trang)."""
    paragraphs = [p.strip() for p in block.text.split("\n\n") if p.strip()]

    # Chia trang thành các "đơn vị" không lớn hơn một chunk
    units: list[tuple[str, bool]] = []  # (đoạn chữ, có phải bảng không)
    for paragraph in paragraphs:
        if _is_table(paragraph):
            units.extend((piece, True) for piece in _split_table(paragraph, size))
        elif len(paragraph) <= size:
            units.append((paragraph, False))
        else:
            # Các mảnh tiếp theo không có dấu hiệu tiêu đề, nên thừa hưởng tiêu đề hiện hành.
            units.extend((piece, False) for piece in _split_long_paragraph(paragraph, size))

    chunks: list[Chunk] = []
    stack: Stack = list(inherited or [])
    chunk_label = _label(stack)  # tiêu đề đang có hiệu lực tại chỗ chunk NÀY bắt đầu
    buffer = ""          # chữ đang gom dần cho chunk hiện tại
    has_table = False    # trong buffer có bảng không
    index = start_index

    def flush(buf: str, label: tuple[str, str], carry_tail: bool) -> str:
        """Chốt buffer thành một Chunk. Trả về phần đuôi gối đầu để mang sang chunk sau."""
        nonlocal index
        if not buf.strip():
            return ""
        chunks.append(
            Chunk(text=buf.strip(), source=block.source, page=block.page, index=index,
                  heading=label[0], path=label[1])
        )
        index += 1
        return _tail(buf, overlap) if carry_tail else ""

    for unit, is_table in units:
        if not is_table:
            # Đơn vị này là tiêu đề? Nếu có thì cập nhật ngăn xếp tiêu đề.
            found = _heading_of(unit, _in_article(stack))
            if found:
                _push(stack, *found)

        if not buffer:
            # Chunk mới bắt đầu ở đây: gán nhãn bằng tiêu đề đang có hiệu lực BÂY GIỜ,
            # chứ không phải bằng Điều nào đó tình cờ bắt đầu muộn hơn bên trong nó.
            chunk_label = _label(stack)
            buffer, has_table = unit, is_table
        elif len(buffer) + len(unit) + 2 <= size:
            # Còn đủ chỗ trong chunk: nối thêm đơn vị này
            buffer = f"{buffer}\n\n{unit}"
            has_table = has_table or is_table
        else:
            # Hết chỗ: chốt chunk hiện tại. Không gối đầu cạnh bảng: nửa dòng bảng còn tệ hơn không gối đầu.
            tail = flush(buffer, chunk_label, carry_tail=not (has_table or is_table))
            chunk_label = _label(stack)
            buffer = f"{tail}\n\n{unit}".strip() if tail else unit
            has_table = is_table

    flush(buffer, chunk_label, carry_tail=False)
    return chunks, stack


def _is_noise(chunk: Chunk, min_chars: int) -> bool:
    """Chunk không chứa đáp án: chỉ có số trang, một dòng bìa, hoặc toàn tiêu đề."""
    text = chunk.text.strip()
    if len(text) < min_chars:
        return True
    if sum(c.isalpha() for c in text) < 20:
        return True
    return all(parse_heading(p) is not None for p in text.split("\n\n"))


def chunk_fixed(blocks: list[PageBlock], size: int, overlap: int) -> list[Chunk]:
    """Bộ cắt cơ sở (CHUNK_MODE=fixed): một cửa sổ `size` ký tự trượt tiến mỗi lần
    size - overlap, từng trang một. Nó không biết gì về đoạn văn, tiêu đề hay bảng,
    và có thể cắt đôi một từ. Chỉ dùng để so sánh trong thí nghiệm."""
    step = max(1, size - overlap)
    kept: list[Chunk] = []
    counters: dict[str, int] = {}
    for block in blocks:
        text = block.text.strip()
        start = 0
        while start < len(text):
            piece = text[start:start + size].strip()
            if piece:
                index = counters.get(block.source, 0)
                counters[block.source] = index + 1
                kept.append(Chunk(text=piece, source=block.source, page=block.page, index=index))
            if start + size >= len(text):
                break
            start += step
    return kept


def chunk_blocks(blocks: list[PageBlock], size: int, overlap: int,
                 min_chars: int | None = None) -> list[Chunk]:
    """Cắt chunk cho mọi trang. Số thứ tự chunk đếm lại từ 0 cho mỗi file nguồn, nên một
    file upload sau sẽ có cùng số thứ tự như khi cả thư mục được nạp một lượt
    (việc lấy chunk kề bên dựa vào index +/- 1 trong cùng một file)."""
    if config.CHUNK_MODE == "fixed":
        return chunk_fixed(blocks, size, overlap)
    min_chars = config.MIN_CHUNK_CHARS if min_chars is None else min_chars
    stack_by_source: dict[str, Stack] = {}   # ngăn xếp tiêu đề cuối trang trước, theo từng file
    kept: list[Chunk] = []
    counters: dict[str, int] = {}

    for block in blocks:
        chunks, stack_by_source[block.source] = chunk_block(
            block, size, overlap, start_index=0,
            inherited=stack_by_source.get(block.source),
        )
        for chunk in chunks:
            if _is_noise(chunk, min_chars):
                continue   # bỏ chunk rác
            chunk.index = counters.get(chunk.source, 0)
            counters[chunk.source] = chunk.index + 1
            chunk.refresh_id()
            kept.append(chunk)

    return kept
