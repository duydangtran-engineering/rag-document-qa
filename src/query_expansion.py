"""Viết đầy đủ các từ viết tắt trong câu hỏi trước khi tìm kiếm.

Vì sao: model embedding chưa bao giờ học được rằng "LĐPCT" nghĩa là
"lao động phi chính thức". Câu hỏi đánh giá "Tỷ lệ LĐPCT ở nông thôn chiếm bao
nhiêu?" vì thế xếp đoạn đúng ở hạng 13, do đoạn đó viết cả cụm từ đầy đủ. Ghi cả hai
dạng vào câu hỏi thì khắc phục được:

    "Tỷ lệ LĐPCT ở nông thôn"  ->  "Tỷ lệ LĐPCT (lao động phi chính thức) ở nông thôn"

Câu hỏi đã mở rộng chỉ dùng để tìm kiếm và xếp hạng lại; model trả lời vẫn thấy
đúng nguyên văn người dùng đã gõ.

Thêm từ viết tắt của riêng bạn trong data/abbreviations.json, ví dụ:
    {"PCCC": "phòng cháy chữa cháy", "CBCNV": "cán bộ công nhân viên"}
Mục trong file đó sẽ ghi đè danh sách có sẵn ở dưới.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache

from . import config

# Chỉ gồm các từ viết tắt không gây nhầm lẫn trong bộ tài liệu hiện có. Mở rộng sai có hại
# hơn là không mở rộng, nên danh sách này giữ ở mức thận trọng.
BUILT_IN: dict[str, str] = {
    # Bảo hiểm / lao động
    "BHXH": "bảo hiểm xã hội",
    "BHXHTN": "bảo hiểm xã hội tự nguyện",
    "BHXHBB": "bảo hiểm xã hội bắt buộc",
    "BHYT": "bảo hiểm y tế",
    "BHTN": "bảo hiểm thất nghiệp",
    "ASXH": "an sinh xã hội",
    "TGXH": "trợ giúp xã hội",
    "LĐPCT": "lao động phi chính thức",
    "LĐCT": "lao động chính thức",
    "LLLĐ": "lực lượng lao động",
    "NLĐ": "người lao động",
    "NSDLĐ": "người sử dụng lao động",
    "HĐLĐ": "hợp đồng lao động",
    # Hành chính / pháp luật
    "UBND": "Ủy ban nhân dân",
    "HĐND": "Hội đồng nhân dân",
    "BLHS": "Bộ luật hình sự",
    "TNHS": "trách nhiệm hình sự",
    # Doanh nghiệp / thống kê
    "SXKD": "sản xuất kinh doanh",
    "DNNN": "doanh nghiệp nhà nước",
}


@lru_cache(maxsize=1)
def _table() -> tuple[dict[str, str], re.Pattern | None]:
    """Dựng bảng viết tắt (danh sách có sẵn + file json của người dùng) và một mẫu regex
    nhận diện chúng. Chỉ chạy một lần (lru_cache), các lần sau dùng lại kết quả."""
    table = dict(BUILT_IN)
    try:
        extra = json.loads(config.ABBREVIATIONS_FILE.read_text(encoding="utf-8"))
        table.update({str(k): str(v) for k, v in extra.items()})
    except FileNotFoundError:
        pass   # không có file bổ sung cũng không sao
    except Exception as exc:  # File hỏng không được làm sập chức năng tìm kiếm.
        print(f"[query_expansion] Bỏ qua {config.ABBREVIATIONS_FILE.name}: {exc}")

    if not table:
        return table, None
    # Xếp từ dài trước, để "BHXHTN" được khớp trước "BHXH". Dùng lookaround thay cho \b
    # vì \b không coi chữ "Đ" luôn là một phần của từ.
    keys = sorted(table, key=len, reverse=True)
    pattern = re.compile(
        r"(?<!\w)(" + "|".join(re.escape(k) for k in keys) + r")(?!\w)", re.IGNORECASE
    )
    return {k.lower(): v for k, v in table.items()}, pattern


def expand(question: str) -> str:
    """Trả về câu hỏi với mọi từ viết tắt được thêm dạng đầy đủ trong ngoặc."""
    table, pattern = _table()
    if pattern is None:
        return question

    def replace(match: re.Match) -> str:
        abbr = match.group(1)
        full = table[abbr.lower()]
        # Người dùng đã viết đầy đủ ngay sau đó ("LĐPCT (lao động phi chính thức)") thì khỏi thêm?
        tail = question[match.end():match.end() + len(full) + 3].lower()
        if full.lower() in tail:
            return abbr
        return f"{abbr} ({full})"

    return pattern.sub(replace, question)
