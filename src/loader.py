"""Đọc tài liệu từ đĩa và trả về các khối chữ (PageBlock) nhớ được chúng đến từ đâu.

Số trang là điểm mấu chốt: không có nó thì về sau không thể hiện được trích dẫn thật.

Đây là file "làm sạch dữ liệu đầu vào" — file dài nhất và nhiều mẹo nhất của dự án. Mỗi quy
tắc làm sạch dưới đây tồn tại vì một lỗi có thật tìm thấy trong 450 chunk đầu tiên:

  * header / footer lặp lại ở mỗi trang và số trang bị loại bỏ -> nếu không thì dòng
    "Tổng quan và phân tích chính sách bảo hiểm xã hội" bị embedding vào ~80 chunk và
    khiến mọi chunk của báo cáo trông hơi giống nhau.
  * trang mục lục / danh mục hình bị bỏ    -> chúng chứa tiêu đề các phần nên thắng
    trong tìm kiếm theo độ giống mà lại không chứa đáp án nào.
  * bảng được đọc thành bảng (giữ dòng tiêu đề cột, mỗi hàng một dòng) thay vì một đống
    ô lẫn lộn -> "Bộ Tài chính" từng là một đáp án mà không có tên cột bên cạnh.
  * nhận diện tiêu đề nghiêm ngặt: một tiêu đề phải trông giống tiêu đề, chứ không phải
    chỉ cần bắt đầu bằng chữ "Chương" hay một từ viết hoa.

Luồng chính: load_document() -> load_pdf_with_report() -> (mỗi trang) _page_items()
-> strip_running_lines() -> is_index_page() -> _render_page() -> danh sách PageBlock.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pymupdf  # thư viện đọc PDF (PyMuPDF); tên cũ `fitz` đã lỗi thời
from docx import Document as DocxDocument

from . import config


@dataclass
class PageBlock:
    """Một khối chữ (thường là một trang) cùng vị trí của nó trong file nguồn."""

    text: str
    page: int  # đếm từ 1. Với DOCX/TXT ta dùng số trang giả.
    source: str  # tên file


# --------------------------------------------------------------------------- #
# Tiêu đề (nhận diện "Điều 5.", "II. ...", "1.2 ..." là đầu mục)
# --------------------------------------------------------------------------- #

# PDF cho ta những chỗ xuống dòng cứng ngay giữa câu và KHÔNG có dòng trống giữa các
# đoạn văn. Tách theo "\n\n" vì thế trả về cả trang như một khối, làm hỏng việc cắt chunk
# theo đoạn và phá nhận diện tiêu đề. Nên ta dựng lại ranh giới đoạn văn từ các ký hiệu
# đánh số mà văn bản pháp luật / chính sách Việt Nam dùng ở đầu mỗi khoản.
LINE_START_MARKER = re.compile(
    r"^[“\"']?\s*(?:"
    r"(?:Điều|ĐIỀU|Chương|CHƯƠNG|Mục|MỤC|Phần|PHẦN|Phụ\s+lục|PHỤ\s+LỤC)\s+[0-9IVXLC]+"
    r"|\d+[a-zđ]?\s*[.)]"      # 1.   4)   3a.   (khoản)
    r"|\d+\.\d+"               # 3.2        (mục trong phụ lục)
    r"|[a-zđ]\s*\)"            # a)   đ)    (điểm)
    r")"
)

MAX_HEADING_LINE = 120   # một dòng tiêu đề dài tối đa chừng này ký tự
# Tiêu đề xuống dòng làm hai ("II. TÌNH HÌNH ... VÀ DOANH" / "NGHIỆP GIẢI THỂ") được
# gộp lại thành một đoạn, có thể dài hơn một dòng.
MAX_MERGED_HEADING = 200
# "3. Doanh nghiệp đang hoạt động có kết quả sản xuất kinh doanh": tiêu đề đánh số viết
# kiểu câu thường. Chỉ chấp nhận khi là CẢ MỘT đoạn (xem parse_heading), ngắn, không có
# dấu câu — một khoản luật "1. Người nào ... thì bị phạt tù ..." luôn có dấu câu.
MAX_SENTENCE_HEADING = 100

# "Điều 4. Điều khoản chuyển tiếp", "PHẦN II: GIỚI THIỆU", "Chương IV", "PHỤ LỤC 3 PHƯƠNG PHÁP"
# Sau số phải là dấu phân cách (. : – -) hoặc hết dòng.
# Nhờ vậy loại được dòng thân bài bị xuống dòng như "Chương IV, Luật Bảo hiểm xã hội."
# hay "Điều 18 như sau:", mà mẫu cũ từng vui vẻ nhận nhầm là tiêu đề.
_STRUCT = re.compile(
    r"^[“\"']?\s*(Điều|ĐIỀU|Chương|CHƯƠNG|Mục|MỤC|Phần|PHẦN|PART|Part|Phụ\s*lục|PHỤ\s*LỤC)"
    r"\s*([0-9]{1,3}|[IVXLC]{1,6})\b\s*(?P<rest>.*)$"
)
_ROMAN = re.compile(r"^([IVX]{1,4})\s*[.)]\s+(?P<rest>\S.*)$")
# 1.1  1.1.2.  — mỗi phần tối đa 2 chữ số và phần đầu khác 0, nên một số đo như
# "0.1964 mean_S" hay "2.000" không bao giờ bị nhận nhầm là số mục.
_DECIMAL = re.compile(r"^([1-9][0-9]?(?:\.[0-9]{1,2})+)\.?\s+(?P<rest>\S.*)$")
_NUMBERED = re.compile(r"^([0-9]{1,2})\s*[.)]\s+(?P<rest>\S.*)$")

_STRUCT_LEVEL = {"phần": 1, "part": 1, "chương": 1, "phụ lục": 1, "mục": 2, "điều": 3}

# Các cấp, dùng để dựng đường dẫn "tôi đang ở đâu trong tài liệu":
#   1 Phần / Chương / Phụ lục     2 Mục, I., CHỮ HOA không đánh số     3 Điều, 1. CHỮ HOA
#   4+ 1.1 / 1.1.2


def _letters(text: str) -> list[str]:
    """Các ký tự là chữ cái trong đoạn (bỏ số, dấu câu, khoảng trắng)."""
    return [c for c in text if c.isalpha()]


def _upper_ratio(text: str) -> float:
    """Tỉ lệ chữ HOA trong các chữ cái (0..1). Gần 1 = viết hoa toàn bộ."""
    letters = _letters(text)
    return sum(1 for c in letters if c.isupper()) / len(letters) if letters else 0.0


def _looks_like_caps_title(text: str) -> bool:
    """Tiêu đề mục VIẾT HOA TOÀN BỘ: nhiều từ, không giống mã / công thức / tiêu đề cột bảng."""
    text = text.strip()
    if len(_letters(text)) < 8 or _upper_ratio(text) < 0.85:
        return False
    if len(text.split()) < 2:  # "MANHATTAN" chỉ là một từ, không phải tên mục.
        return False
    # "… THỜI ĐIỂM 31/12 THEO NGÀNH KINH TẾ": ngày tháng thì được, dấu gạch chéo nào khác thì không.
    if any(ch in re.sub(r"\b\d{1,2}/\d{1,4}\b", "", text) for ch in "_=/()[]{}<>|*%"):
        # BRIGHT_THRESHOLD, (DY/DX), ...
        return False
    if re.search(r"\s\d{1,3}$", text) or text.endswith((",", ";")):  # dòng mục lục / còn dang dở giữa câu
        return False
    digits = sum(c.isdigit() for c in text)
    return digits <= 0.25 * len(_letters(text))


def _sentence_title(line: str, rest: str) -> bool:
    """Dòng đánh số kiểu "3. Doanh nghiệp đang hoạt động..." có đủ giống một tiêu đề viết kiểu câu thường không."""
    return (len(line) <= MAX_SENTENCE_HEADING and rest[:1].isupper()
            and len(rest.split()) >= 3 and not re.search(r"[,;:!?…]", line)
            and not line.rstrip().endswith(".") and len(_letters(rest)) >= 10)


def parse_heading(line: str, paragraph: bool = False) -> tuple[int, str, str] | None:
    """(cấp, tiêu đề, loại) nếu dòng là một tiêu đề đứng riêng, ngược lại trả về None.

    Đây là hàm nhận diện tiêu đề trung tâm; chunker.py cũng gọi nó để biết chunk thuộc mục nào.

    loại là "struct" cho dòng có tiền tố cấu trúc (Điều 5., II., 1.2.) và
    "caps" cho tiêu đề VIẾT HOA không đánh số. Một dòng "caps" nằm ngay dưới một tiêu đề
    thường là dòng thứ hai bị xuống dòng của nó ("Chương II" / "QUY HOẠCH ĐÔ THỊ").

    Giới hạn độ dài quan trọng không kém mẫu nhận diện: một câu thân bài như
    "theo Điều 5, Chương I, Luật BHXH năm 2014: Mức đóng..." cũng chứa chữ "Điều"
    nhưng dài và có dấu phẩy ngay sau số.
    """
    line = line.strip()
    if not line or len(line) > (MAX_MERGED_HEADING if paragraph else MAX_HEADING_LINE):
        return None
    title = line.strip("“\"'").rstrip(".:").strip()
    title = re.sub(r"^([^\W\d_]+)(\d)", r"\1 \2", title)  # "PHẦN2" -> "PHẦN 2" (thêm khoảng trắng)

    # Dòng chấm chấm "........" thuộc về mục lục, không bao giờ là tiêu đề.
    if re.search(r"\.{4,}|…{2,}", line):
        return None

    m = _STRUCT.match(line)
    if m:
        keyword = re.sub(r"\s+", " ", m.group(1).lower())
        rest = m.group("rest")
        after_number = line[m.end(2):]
        delimited = rest == "" or bool(re.match(r"\s*[.:–—-]", after_number))
        # "Chương II QUY HOẠCH ĐÔ THỊ" (hai dòng bị xuống dòng đã gộp lại) hoặc "PHỤ LỤC 3 PHƯƠNG PHÁP"
        shouted = rest != "" and rest[:1].isupper() and _upper_ratio(rest) >= 0.85
        if delimited or shouted:
            return _STRUCT_LEVEL[keyword], title, "struct"
        return None

    m = _ROMAN.match(line)
    if m and m.group("rest")[0].isupper():
        return 2, title, "struct"

    m = _DECIMAL.match(line)
    if m and m.group("rest")[0].isupper():
        return 3 + m.group(1).count("."), title, "struct"

    m = _NUMBERED.match(line)
    if m and (_looks_like_caps_title(m.group("rest"))
              or (paragraph and _sentence_title(line, m.group("rest")))):
        return 3, title, "struct"

    if _looks_like_caps_title(line):
        return 2, title, "caps"
    return None


def is_heading_line(line: str) -> bool:
    """Dòng này có phải tiêu đề không (True/False)."""
    return parse_heading(line) is not None


# --------------------------------------------------------------------------- #
# Dựng lại đoạn văn (reflow): nối các dòng bị xuống dòng cứng thành đoạn hoàn chỉnh
# --------------------------------------------------------------------------- #

_LEADER = re.compile(r"\.{5,}|…{2,}|(?:\. ){5,}")


def _reflow(text: str) -> str:
    """Nối các dòng bị xuống dòng lại thành đoạn văn, mỗi khoản một đoạn."""
    paragraphs: list[str] = []
    current: list[str] = []
    previous_was_heading = False

    def flush() -> None:
        if current:
            paragraphs.append(" ".join(current))
            current.clear()

    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if not line:
            flush()  # Dòng trống thật sự luôn là chỗ ngắt đoạn.
            previous_was_heading = False
            continue

        heading = parse_heading(line)
        if heading:
            flush()
            # Tiêu đề dài bị xuống dòng sang dòng thứ hai. Chỉ dòng CHỮ HOA không đánh số
            # mới được gộp vào tiêu đề phía trên: hai tiêu đề liên tiếp như
            # "PHẦN II: ..." và "I. KHUNG PHÁP LÝ" khác cấp nên phải tách riêng.
            if (previous_was_heading and heading[2] == "caps"
                    and len(paragraphs[-1]) + len(line) + 1 <= MAX_MERGED_HEADING):
                paragraphs[-1] = f"{paragraphs[-1]} {line}"
            else:
                paragraphs.append(line)  # Tiêu đề đứng riêng một đoạn, không bị nuốt vào đoạn khác.
            previous_was_heading = True
            continue

        if current and LINE_START_MARKER.match(line):
            flush()  # Một khoản đánh số mới bắt đầu ở đây.
        current.append(line)
        previous_was_heading = False

    flush()
    return "\n\n".join(p for p in paragraphs if p)


def _clean(text: str) -> str:
    """Chuẩn hoá khoảng trắng, rồi dựng lại cấu trúc đoạn văn."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    return _reflow(text).strip()


# --------------------------------------------------------------------------- #
# PDF: bảng (đổi bảng thành định dạng Markdown để giữ tên cột bên cạnh từng số)
# --------------------------------------------------------------------------- #

MAX_TABLE_COLS = 12     # bảng nhiều cột hơn mức này coi là không phải bảng thật
MIN_TABLE_FILL = 0.55  # tỉ lệ ô không rỗng; biểu đồ bị nhận nhầm là bảng thì phần lớn ô rỗng


def _cell(value) -> str:
    """Làm sạch nội dung một ô: gộp khoảng trắng / xuống dòng thành một dấu cách."""
    return re.sub(r"\s+", " ", (value or "").replace("\n", " ")).strip()


def table_to_markdown(rows: list[list]) -> str | None:
    """Đổi một bảng của PyMuPDF thành bảng Markdown, hoặc None nếu nó không phải bảng thật.

    * hàng / cột rỗng bị bỏ (ô gộp để lại rất nhiều ô rỗng)
    * hàng có ô đầu tiên rỗng là phần nối tiếp của hàng phía trên (một ô bị xuống dòng
      qua nhiều dòng thì PyMuPDF trả về thành nhiều hàng)
    * hàng tiêu đề luôn là dòng đầu tiên, và chunker lặp lại nó ở mọi chunk mà bảng
      bị cắt ra, để một ô số liệu không bao giờ mất tên cột của nó
    """
    grid = [[_cell(c) for c in row] for row in rows if row]
    grid = [r for r in grid if any(r)]
    if len(grid) < 2:
        return None
    width = max(len(r) for r in grid)
    grid = [r + [""] * (width - len(r)) for r in grid]
    keep = [j for j in range(width) if any(r[j] for r in grid)]
    grid = [[r[j] for j in keep] for r in grid]
    width = len(keep)
    if width < 2 or width > MAX_TABLE_COLS:
        return None

    merged: list[list[str]] = []
    for i, row in enumerate(grid):
        if i > 0 and merged and not row[0]:
            for j, value in enumerate(row):
                if value:
                    merged[-1][j] = f"{merged[-1][j]} {value}".strip()
        else:
            merged.append(list(row))
    if len(merged) < 2:
        return None

    filled = sum(1 for r in merged for c in r if c)
    if filled / (len(merged) * width) < MIN_TABLE_FILL:
        return None
    # Bảng toàn số trơn không có chữ nào chỉ là nhãn dữ liệu của một biểu đồ.
    if sum(1 for r in merged for c in r if any(ch.isalpha() for ch in c)) < 2:
        return None

    def line(cells: list[str]) -> str:
        """Ghép một hàng thành dòng Markdown "| a | b | c |"."""
        return "| " + " | ".join(c.replace("|", "/") for c in cells) + " |"

    out = [line(merged[0]), "| " + " | ".join("---" for _ in range(width)) + " |"]
    out.extend(line(r) for r in merged[1:])
    return "\n".join(out)


# Một số PDF (dàn trang từng ký tự một) khiến table.extract() của PyMuPDF trả về ô bị hỏng:
# chữ dính liền ("Sốdoanhnghiệpđanghoạtđộng"), chữ số rời rạc ("228 267 . ."). Đọc cùng
# hình chữ nhật của ô đó bằng page.get_text() thì ra chữ sạch.
_GLUED_WORD = re.compile(r"[^\W\d_]{15,}")          # không từ tiếng Việt nào dài thế này
_STRAY_PUNCT = re.compile(r"(?:^|\s)[.,](?:\s|$)|\s[.,]\d")  # " . ." hoặc " .401"


def _garbled(rows: list[list]) -> bool:
    """Nội dung bảng có bị hỏng (chữ dính liền, dấu chấm lạc) không?"""
    text = " ".join(_cell(c) for row in rows for c in row if c)
    return bool(_GLUED_WORD.search(text) or _STRAY_PUNCT.search(text))


def _table_rows(page, table) -> list[list]:
    """Lấy các hàng của bảng; nếu extract() cho ra chữ hỏng thì đọc lại từng ô bằng get_text()."""
    rows = table.extract()
    if not _garbled(rows):
        return rows
    try:
        return [[page.get_text("text", clip=tuple(cell)) if cell else "" for cell in row.cells]
                for row in table.rows]
    except Exception:  # thà giữ cái extract() đã đưa còn hơn mất cả bảng
        return rows


def _good_tables(page) -> list[tuple[tuple, str]]:
    """Các bảng CÓ KẺ VIỀN mà PyMuPDF tìm thấy trên trang, dạng [(khung, markdown), ...]."""
    try:
        found = page.find_tables().tables
    except Exception:  # PyMuPDF bản cũ, hoặc trang lạ: quay về dùng chữ thường
        return []
    tables = []
    for table in found:
        md = table_to_markdown(_table_rows(page, table))
        if md:
            tables.append((tuple(table.bbox), md))
    return tables


# --------------------------------------------------------------------------- #
# PDF: một trang -> các mục (items), rồi làm sạch ở mức cả tài liệu
# --------------------------------------------------------------------------- #

# --------------------------------------------------------------------------- #
# PDF: bảng KHÔNG CÓ KẺ VIỀN, dựng lại từ toạ độ của từng mẩu chữ
# --------------------------------------------------------------------------- #
# find_tables() cần các đường viền ô được vẽ ra. Báo cáo thống kê đầy rẫy những bảng
# không có viền (trang 44 của báo cáo doanh nghiệp: "Các địa phương đứng đầu
# và cuối…"), và PyMuPDF tìm được bao nhiêu bảng như thế còn tuỳ phiên bản: bản 1.28
# chỉ tìm được một bảng trong cả báo cáo 566 trang. Chữ thường của một bảng như vậy là
# một mớ lẫn theo từng cột — "Bạc Liêu TP. Hồ Chí Minh" trên một dòng, "92,6 36,4"
# ở chỗ khác — nên cả bước tìm kiếm lẫn model đều không biết con số nào thuộc tỉnh nào.
# Dựng lại các hàng từ toạ độ thì khắc phục được, và không phụ thuộc phiên bản PyMuPDF.
# Các hằng số bên dưới là ngưỡng (đơn vị pt = điểm, 1/72 inch) để quyết định "cùng một hàng", "cùng một ô"...

_NUMBER = re.compile(r"^[-–+]?\(?\d[\d.,]*\)?%?$|^[-–]$|^\.{2,3}$")
_YEAR = re.compile(r"^(19|20)\d\d$")
SPAN_GAP = 6.0        # pt: khoảng trống rộng hơn mức này giữa hai mẩu của một dòng = hai ô khác nhau
ROW_TOLERANCE = 2.5    # pt: các ô của cùng một hàng có tâm theo chiều dọc gần như trùng nhau
MIN_DATA_ROWS = 3
HEADER_REACH = 55.0    # pt: dòng tiêu đề cột được nằm cao hơn hàng dữ liệu đầu tiên tối đa chừng này
REGION_GAP = 90.0      # pt: hai nhóm hàng cách nhau xa hơn mức này là hai bảng riêng


def _fragments(page) -> list[tuple[float, float, float, float, str]]:
    """Mọi mẩu chữ trên trang cùng khung toạ độ của nó; dòng có khoảng trống rộng thì bị tách làm nhiều mẩu."""
    out = []
    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0:
            continue
        for line in block["lines"]:
            current = None
            for span in line["spans"]:
                if not span["text"].strip():
                    continue
                x0, y0, x1, y1 = span["bbox"]
                if current and x0 - current[2] <= SPAN_GAP:
                    current = [current[0], min(current[1], y0), x1, max(current[3], y1),
                               current[4] + span["text"]]
                else:
                    if current:
                        out.append(current)
                    current = [x0, y0, x1, y1, span["text"]]
            if current:
                out.append(current)
    return [(a, b, c, d, re.sub(r"\s+", " ", t).strip()) for a, b, c, d, t in out]


def _yc(f) -> float:
    """Toạ độ tâm theo chiều dọc (y giữa) của một mẩu chữ."""
    return (f[1] + f[3]) / 2


def _rows_by_y(frags: list) -> list[list]:
    """Gom các mẩu chữ có cùng độ cao thành từng hàng, mỗi hàng xếp từ trái sang phải."""
    rows: list[list] = []
    for f in sorted(frags, key=_yc):
        if rows and abs(_yc(f) - sum(map(_yc, rows[-1])) / len(rows[-1])) <= ROW_TOLERANCE:
            rows[-1].append(f)
        else:
            rows.append([f])
    return [sorted(r, key=lambda f: f[0]) for r in rows]


def _is_data_row(row: list) -> bool:
    """Hàng dữ liệu = từ hai ô tách biệt đứng cạnh nhau trở lên, ít nhất một ô là số."""
    # Hàng tiêu đề toàn năm ("2016  2017  2018") không phải dữ liệu.
    if len(row) < 2 or not any(_NUMBER.match(f[4]) and not _YEAR.match(f[4]) for f in row):
        return False
    return all(b[0] >= a[2] - 1 for a, b in zip(row, row[1:]))


def _columns(frags: list) -> list[list[float]]:
    """Gộp các đoạn toạ độ ngang (x) của những ô dữ liệu thành các cột."""
    cols: list[list[float]] = []
    for x0, _, x1, _, _ in sorted(frags, key=lambda f: f[0]):
        if cols and x0 <= cols[-1][1] + 1:
            cols[-1][1] = max(cols[-1][1], x1)
        else:
            cols.append([x0, x1])
    return cols


def _col_of(f, cols) -> int:
    """Mẩu chữ f thuộc cột số mấy (cột mà nó chồng lên nhiều nhất, hoặc cột gần tâm nhất)."""
    overlaps = [min(f[2], c[1]) - max(f[0], c[0]) for c in cols]
    best = max(range(len(cols)), key=lambda j: overlaps[j])
    if overlaps[best] > 0:
        return best
    centre = (f[0] + f[2]) / 2
    return min(range(len(cols)), key=lambda j: abs(centre - (cols[j][0] + cols[j][1]) / 2))


def _layout_table(frags: list, rows: list, width: float):
    """(khung, markdown) cho một nhóm hàng dữ liệu, hoặc None nếu không dựng được bảng."""
    data = [r for r in rows if _is_data_row(r)]
    if len(data) < MIN_DATA_ROWS:
        return None
    top, bottom = data[0], data[-1]
    y_top = min(f[1] for f in top)
    y_bottom = max(f[3] for f in bottom)
    x_left = min(f[0] for r in data for f in r)
    x_right = max(f[2] for r in data for f in r)
    centres = [sum(map(_yc, r)) / len(r) for r in data]
    half_gap = max(8.0, min((b - a for a, b in zip(centres, centres[1:])), default=16) / 2 + 2)

    # Các dòng nằm giữa / quanh các hàng: nhãn bị xuống dòng ("Số doanh nghiệp đang hoạt động"
    # / "thời điểm 31/12/2018 (DN)") thuộc về hàng gần nhất.
    body = [f for r in data for f in r]
    attached: list[tuple[int, tuple]] = []
    data_ids = {id(f) for f in body}
    for f in frags:
        if id(f) in data_ids:
            continue
        y = _yc(f)
        if not (y_top - half_gap <= y <= y_bottom + half_gap):
            continue
        if f[2] - f[0] > 0.6 * width and f[0] < x_left + 5:  # đây là một câu văn, không phải một ô
            continue
        k = min(range(len(centres)), key=lambda i: abs(centres[i] - y))
        if abs(centres[k] - y) <= half_gap:
            attached.append((k, f))
    cols = _columns(body + [f for _, f in attached])
    if len(cols) < 2 or len(cols) > MAX_TABLE_COLS:
        return None

    # Xếp từng mẩu chữ vào ô (hàng, cột) của nó
    grid = [[[] for _ in cols] for _ in data]
    for i, r in enumerate(data):
        for f in r:
            grid[i][_col_of(f, cols)].append(f)
    # "Tên bảng …… | 27": đây là danh mục bảng / hình kèm số trang, không phải dữ liệu.
    numeric = [(j, f[4]) for r in grid for j, cell in enumerate(r) for f in cell
               if _NUMBER.match(f[4])]
    if all(j == len(cols) - 1 and re.fullmatch(r"\d{1,3}", v) for j, v in numeric):
        return None
    for i, f in attached:
        grid[i][_col_of(f, cols)].append(f)

    # Dòng tiêu đề cột: các dòng ngay phía trên hàng đầu tiên, nằm trong bề ngang của bảng.
    header_cells = [[] for _ in cols]
    y_header = y_top
    above = [r for r in rows if r and max(f[3] for f in r) <= y_top - 0.5]
    claimed = {id(f) for _, f in attached}
    for r in reversed(above):
        r = [f for f in r if id(f) not in claimed]
        if not r:
            continue
        if y_header - max(f[3] for f in r) > HEADER_REACH:
            break
        if any(f[2] - f[0] > 0.45 * (x_right - x_left) for f in r):  # tên của bảng
            break
        if any(f[2] < x_left - 5 or f[0] > x_right + 5 for f in r):
            break
        for f in r:
            header_cells[_col_of(f, cols)].append(f)
        y_header = min(f[1] for f in r)

    def text(cell: list) -> str:
        return " ".join(f[4] for f in sorted(cell, key=lambda f: (round(_yc(f)), f[0])))

    header = [text(c) for c in header_cells]
    table = [header] + [[text(c) for c in row] for row in grid]
    md = table_to_markdown(table)
    if not md:
        return None
    bbox = (x_left - 1, y_header - 1, x_right + 1, y_bottom + 1)
    return bbox, md


def _layout_tables(page) -> list[tuple[tuple, str]]:
    """Tìm và dựng các bảng không viền trên một trang, dạng [(khung, markdown), ...]."""
    frags = _fragments(page)
    if not frags:
        return []
    rows = _rows_by_y(frags)
    width = page.rect.width
    # Tách các hàng dữ liệu thành các bảng riêng ở chỗ có khoảng trống dài hoặc một câu văn chen giữa.
    groups: list[list] = [[]]
    last_y = None
    for r in rows:
        y = sum(map(_yc, r)) / len(r)
        sentence = len(r) == 1 and r[0][2] - r[0][0] > 0.6 * width
        if sentence and groups[-1]:
            groups.append([])
            last_y = None
            continue
        if _is_data_row(r):
            if last_y is not None and y - last_y > REGION_GAP:
                groups.append([])
            last_y = y
        groups[-1].append(r)
    tables = []
    for g in groups:
        found = _layout_table(frags, rows if len(groups) == 1 else g, width)
        if found:
            tables.append(found)
    return tables


def _inside(bb, x, y) -> bool:
    """Điểm (x, y) có nằm trong khung bb không (nới ra 2pt cho dễ)."""
    return bb[0] - 2 <= x <= bb[2] + 2 and bb[1] - 2 <= y <= bb[3] + 2


def _page_items(page) -> list[list]:
    """Trang dưới dạng danh sách có thứ tự gồm ["text", chữ] / ["table", markdown].

    Các khối được đọc theo đúng thứ tự đọc của chính PDF (KHÔNG sắp theo vị trí: báo cáo này
    chia hai cột, sắp theo y sẽ làm hai cột xen lẫn nhau). Bảng thế chỗ cho đoạn chữ đầu tiên
    nằm trong nó; các chữ khác nằm trong bảng bị bỏ qua (vì đã có trong bảng).
    """
    tables = _good_tables(page)
    if not tables:
        # Mục lục cũng có các hàng "tiêu đề  số trang"; nó phải được giữ là chữ thường
        # để is_index_page() nhận ra và loại bỏ.
        plain = [["text", b[4]] for b in page.get_text("blocks") if b[6] == 0]
        if not is_index_page(plain):
            tables = _layout_tables(page)
    items: list[list] = []
    used: set[int] = set()
    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0:  # khối này là ảnh, bỏ qua
            continue
        kept: list[str] = []
        for line in block["lines"]:
            x0, y0, x1, y1 = line["bbox"]
            inside = next((i for i, (bb, _) in enumerate(tables)
                           if _inside(bb, (x0 + x1) / 2, (y0 + y1) / 2)), None)
            if inside is None:
                kept.append("".join(s["text"] for s in line["spans"]))
                continue
            if kept:
                items.append(["text", "\n".join(kept) + "\n"])
                kept = []
            if inside not in used:
                used.add(inside)
                items.append(["table", tables[inside][1]])
        if kept:
            items.append(["text", "\n".join(kept) + "\n"])
    items.extend(["table", md] for i, (_, md) in enumerate(tables) if i not in used)
    return items


_PAGE_NUMBER = re.compile(r"^\d{1,3}$")
EDGE_LINES = 3  # bao nhiêu dòng ở đầu / cuối trang được tính là "mép trang" (nơi header/footer nằm)


def _running_key(line: str) -> str:
    """Dòng đã bỏ số trang, để '4 Tên báo cáo' và 'Tên báo cáo 5' được coi là một.
    Các con số còn lại đổi thành "#" nên "Trang 4" và "Trang 5" cũng khớp nhau."""
    line = re.sub(r"^\d{1,3}\s+|\s+\d{1,3}$", "", line.strip())
    return re.sub(r"\d+", "#", re.sub(r"\s+", " ", line))


def _can_repeat(key: str) -> bool:
    """Dòng có hình dạng này có thể là header / footer lặp lại không?

    Đây là chỗ SỬA LỖI quan trọng. Một con số trơn như "92,6" biến thành "#,#" — mọi số thập
    phân trong mọi bảng đều thế. Trong báo cáo thống kê, bảng hay nằm cuối trang, nên "#,#"
    xuất hiện ở mép của một phần ba số trang và từng bị xoá Ở MỌI NƠI, làm mất một nửa
    số liệu của báo cáo (Bạc Liêu 92,6, Hưng Yên 99,0 ...). Header thật thì có chữ trong
    đó; loại duy nhất không có chữ mà vẫn được giữ là ngày in ("#/#/#").
    """
    if not key or key == "#":
        return False
    return len(_letters(key)) >= 3 or "/" in key


def _all_lines(items: list[list]) -> list[tuple[int, int, str]]:
    """(số thứ tự mục, số thứ tự dòng, chữ) của mọi dòng chữ không rỗng trên trang."""
    return [
        (i, j, ln.strip())
        for i, (kind, content) in enumerate(items) if kind == "text"
        for j, ln in enumerate(content.split("\n")) if ln.strip()
    ]


def _edge_positions(items: list[list]) -> list[tuple[int, int, str]]:
    """Các dòng đầu / cuối của chữ trên trang (nơi header/footer thường nằm)."""
    lines = _all_lines(items)
    if len(lines) <= 2 * EDGE_LINES:
        return lines
    return lines[:EDGE_LINES] + lines[-EDGE_LINES:]


def strip_running_lines(pages: list[list[list]]) -> list[str]:
    """Xoá số trang và các dòng header/footer lặp lại. Trả về danh sách những dòng đã xoá.

    Cách làm: đếm xem dòng nào xuất hiện ở mép của ít nhất 30% số trang (tối thiểu 3 trang)
    thì coi là header/footer lặp lại, rồi xoá nó ở mọi trang.
    """
    if not pages:
        return []
    counts: Counter = Counter()
    for items in pages:
        for key in {_running_key(t) for _, _, t in _edge_positions(items)}:
            counts[key] += 1
    threshold = max(3, math.ceil(0.3 * len(pages)))
    repeated = {k for k, n in counts.items()
                if n >= threshold and len(pages) >= 4 and _can_repeat(k)}

    for items in pages:
        lines = _all_lines(items)
        drop = {(i, j) for i, j, t in _edge_positions(items) if _PAGE_NUMBER.match(t)}
        for position, (i, j, t) in enumerate(lines):
            if _running_key(t) not in repeated:
                continue
            # Header không phải lúc nào cũng nằm trong các dòng đầu theo thứ tự đọc (trang
            # hai cột, khối tiêu đề): xoá nó dù nằm ở đâu, cùng với số trang in ngay cạnh nó.
            drop.add((i, j))
            for k in (position - 1, position + 1):
                if 0 <= k < len(lines) and _PAGE_NUMBER.match(lines[k][2]):
                    drop.add(lines[k][:2])
        if not drop:
            continue
        for i, item in enumerate(items):
            if item[0] != "text":
                continue
            item[1] = "\n".join(
                ln for j, ln in enumerate(item[1].split("\n")) if (i, j) not in drop)
    return sorted(repeated)


_TOC_TITLE = re.compile(
    r"^(MỤC\s+LỤC|DANH\s+MỤC.*|TABLE\s+OF\s+CONTENTS|CONTENTS)$", re.IGNORECASE)


def _is_index_line(line: str) -> bool:
    """Dòng này có kiểu dòng của mục lục không (số trang trơn, hoặc "Tiêu đề ........ 12")."""
    line = line.strip()
    return bool(
        re.fullmatch(r"\d{1,3}", line)                       # bare page number
        or _LEADER.search(line)                              # "Tiêu đề ........ 12"
        or re.search(r"[^\d\s]\s*\.{2,}\s*\d{1,3}$", line)
    )


_CAPTION = re.compile(r"^(Hình|Bảng|Biểu đồ|Figure|Table)\s*\d+\s*[.:]", re.IGNORECASE)
_BARE_CAPTION = re.compile(r"^(Hình|Bảng|Biểu đồ|Figure|Table)\s*\d+\s*[.:]?\s*$", re.IGNORECASE)
MAX_PROSE_LINES = 2
MIN_LIST_CAPTIONS = 5  # một trang có chừng này dòng "Hình N." = đó là danh mục hình


def _is_prose_line(line: str) -> bool:
    """Một dòng văn xuôi: nhiều từ, chủ yếu chữ thường, không phải chú thích hình/bảng."""
    if len(line.split()) < 6 or _CAPTION.match(line.strip()) or _LEADER.search(line):
        return False
    return _upper_ratio(line) < 0.3


def is_index_page(items: list[list]) -> bool:
    """Trang mục lục / danh mục hình: phần lớn là tiêu đề và số trang.

    Trang như vậy đầy tên các phần nên xếp hạng cao với những câu hỏi nhắc đến một chủ đề,
    nhưng không bao giờ chứa đáp án. Chỉ những trang mà một tỉ lệ lớn các dòng là số trơn
    hoặc dòng chấm chấm mới bị loại, nên trang bình thường chỉ tình cờ nhắc đến số trang vẫn an toàn.
    """
    lines = [ln.strip() for kind, c in items if kind == "text" for ln in c.split("\n") if ln.strip()]
    if len(lines) < 8:
        return False
    # Trang biểu đồ cũng đầy số trơn (nhãn trục) nhưng có các câu văn quanh biểu đồ;
    # mục lục thì không có.
    # Danh mục hình / bảng: một cột các mục "Hình N." / "Bảng N.".
    if sum(bool(_CAPTION.match(ln)) for ln in lines) >= MIN_LIST_CAPTIONS:
        return True
    prose = 0
    for previous, line in zip([""] + lines, lines):
        # "Hình 7." và tiêu đề của nó thường bị tách thành hai dòng riêng.
        if _BARE_CAPTION.match(previous):
            continue
        prose += _is_prose_line(line)
    if prose > MAX_PROSE_LINES:
        return False
    # Mục lục chỉ có số trang (1-3 chữ số). Một bảng thống kê, đọc mỗi ô một dòng, còn có
    # "2492", "111,2", "0301215249": trang như vậy là dữ liệu, và từng bị coi nhầm là
    # trang mục lục khiến mất 37 trang của báo cáo doanh nghiệp.
    data_numbers = sum(bool(re.fullmatch(r"[-–]?\d[\d.,]*", ln)) and not re.fullmatch(r"\d{1,3}", ln)
                       for ln in lines)
    if data_numbers >= 5:
        return False
    share = sum(_is_index_line(ln) for ln in lines) / len(lines)
    titled = any(_TOC_TITLE.match(ln) for ln in lines[:4])
    return share >= (0.18 if titled else 0.3)


def _render_page(items: list[list]) -> str:
    """Dựng lại đoạn văn cho các đoạn chữ, giữ nguyên bảng, rồi nối tất cả bằng dòng trống."""
    parts: list[str] = []
    run: list[str] = []

    def flush_run() -> None:
        if run:
            text = "\n".join(ln for ln in "\n".join(run).split("\n") if not _LEADER.search(ln))
            cleaned = _clean(text)
            if cleaned:
                parts.append(cleaned)
            run.clear()

    for kind, content in items:
        if kind == "text":
            run.append(content)
        else:
            flush_run()
            parts.append(content)
    flush_run()
    return "\n\n".join(parts)


def _load_pdf_raw(path: Path) -> tuple[list[PageBlock], dict]:
    """Bộ đọc cơ sở: chữ mỗi trang đúng như PyMuPDF trả về.

    Không bỏ header/footer, không bỏ trang mục lục, không đọc bảng, không dựng lại đoạn văn.
    Đây là cách làm của một bài hướng dẫn "RAG cơ bản", và là mốc để so sánh hiệu quả của việc
    làm sạch trong load_pdf_with_report (CLEAN_LOADER=0, xem eval/run_compare.py).
    """
    blocks: list[PageBlock] = []
    with pymupdf.open(path) as doc:
        total = len(doc)
        for number, page in enumerate(doc, start=1):
            text = page.get_text().strip()
            if text:
                blocks.append(PageBlock(text=text, page=number, source=path.name))
    report = {"pages": total, "kept_pages": len(blocks), "index_pages": [],
              "running_lines": [], "tables": 0}
    return blocks, report


def load_pdf_with_report(path: Path) -> tuple[list[PageBlock], dict]:
    """Đọc một PDF đã làm sạch. Trả về (các PageBlock, báo cáo) — báo cáo gồm số trang, số trang
    giữ lại, trang mục lục bị bỏ, dòng header/footer đã xoá và số bảng tìm được."""
    if not config.CLEAN_LOADER:
        return _load_pdf_raw(path)
    with pymupdf.open(path) as doc:
        pages = [_page_items(page) for page in doc]   # mỗi trang -> danh sách chữ / bảng

    running = strip_running_lines(pages)   # xoá header/footer và số trang
    blocks: list[PageBlock] = []
    index_pages: list[int] = []
    for number, items in enumerate(pages, start=1):
        if is_index_page(items):   # trang mục lục -> bỏ qua hẳn
            index_pages.append(number)
            continue
        text = _render_page(items)
        if text:
            blocks.append(PageBlock(text=text, page=number, source=path.name))
    report = {
        "pages": len(pages),
        "kept_pages": len(blocks),
        "index_pages": index_pages,
        "running_lines": running,
        "tables": sum(1 for items in pages for kind, _ in items if kind == "table"),
    }
    return blocks, report


def load_pdf(path: Path) -> list[PageBlock]:
    """Đọc PDF, chỉ trả về các PageBlock (bỏ phần báo cáo)."""
    return load_pdf_with_report(path)[0]


# --------------------------------------------------------------------------- #
# DOCX / TXT / hàm điều phối theo đuôi file
# --------------------------------------------------------------------------- #

def load_docx(path: Path) -> list[PageBlock]:
    """DOCX không có trang thật. Ta gom các đoạn văn thành "trang giả" ~3000 ký tự
    để trích dẫn vẫn trỏ tới một vùng hẹp, dễ tìm của file."""
    doc = DocxDocument(path)

    parts: list[str] = [p.text for p in doc.paragraphs if p.text.strip()]

    # Bảng thường chứa chính các con số của chính sách nên không được bỏ qua.
    for table in doc.tables:
        rows = [[_cell(c.text) for c in row.cells] for row in table.rows]
        markdown = table_to_markdown(rows)
        if markdown:
            parts.append(markdown)
            continue
        for row in rows:
            cells = [c for c in row if c]
            if cells:
                parts.append(" | ".join(cells))

    blocks: list[PageBlock] = []
    buffer: list[str] = []
    size = 0
    pseudo_page = 1

    def make(texts: list[str], page: int) -> PageBlock:
        # Bảng Markdown phải sống sót qua _clean (hàm này nối lại các dòng), nên giữ riêng ra.
        out: list[str] = []
        run: list[str] = []
        for t in texts:
            if t.startswith("|"):
                if run:
                    out.append(_clean("\n\n".join(run)))
                    run = []
                out.append(t)
            else:
                run.append(t)
        if run:
            out.append(_clean("\n\n".join(run)))
        return PageBlock(text="\n\n".join(o for o in out if o), page=page, source=path.name)

    for part in parts:
        buffer.append(part)
        size += len(part)
        if size >= 3000:
            blocks.append(make(buffer, pseudo_page))
            buffer, size = [], 0
            pseudo_page += 1

    if buffer:
        blocks.append(make(buffer, pseudo_page))
    return [b for b in blocks if b.text]


def load_text(path: Path) -> list[PageBlock]:
    """Đọc file .txt / .md: coi cả file là một trang."""
    text = _clean(path.read_text(encoding="utf-8", errors="ignore"))
    return [PageBlock(text=text, page=1, source=path.name)] if text else []


def load_document(path: Path) -> list[PageBlock]:
    """Điểm vào chính: đọc một file bất kỳ (PDF / DOCX / TXT / MD) theo đuôi file."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return load_pdf(path)
    if suffix == ".docx":
        return load_docx(path)
    if suffix in {".txt", ".md"}:
        return load_text(path)
    raise ValueError(f"Unsupported file type: {path.name}")  # định dạng chưa hỗ trợ


def load_directory(directory: Path, extensions: set[str]) -> list[PageBlock]:
    """Đọc mọi file hợp lệ trong một thư mục (kể cả thư mục con), theo thứ tự tên file."""
    blocks: list[PageBlock] = []
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in extensions:
            blocks.extend(load_document(path))
    return blocks
