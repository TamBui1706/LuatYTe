"""
text_chunker.py — Phân tích và chia nhỏ toàn văn Luật 15/2023/QH15
thành các chunk theo từng Điều luật, kèm metadata chi tiết.

Cấu trúc file luật:
  Chương I                        ← tiêu đề chương
  NHỮNG QUY ĐỊNH CHUNG            ← tên chương (ALL CAPS)
  Mục 1. TÊN MỤC                  ← mục (tùy chọn)
  Điều 1. Tên điều                ← bắt đầu một article chunk
    Nội dung điều...
  Điều 2. ...
"""
import re
import json
import unicodedata
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Optional

from loguru import logger


# ─── Data Model ──────────────────────────────────────────────────────────────

@dataclass
class LawChunk:
    id: str                    # e.g. "dieu_1"
    type: str                  # "law_article"
    chapter_num: str           # e.g. "I"
    chapter_title: str         # e.g. "NHỮNG QUY ĐỊNH CHUNG"
    section_title: Optional[str]  # e.g. "QUYỀN CỦA NGƯỜI BỆNH" (or None)
    article_num: int           # e.g. 1
    article_title: str         # e.g. "Phạm vi điều chỉnh"
    content: str               # nội dung điều luật
    full_text: str             # tiêu đề + nội dung (dùng để embed)
    source: str = "Luật 15/2023/QH15 - Luật Khám bệnh, Chữa bệnh"
    source_url: str = "https://thuvienphapluat.vn/van-ban/The-thao-Y-te/Luat-15-2023-QH15-kham-benh-chua-benh-372143.aspx"
    keywords: List[str] = None

    def __post_init__(self):
        if self.keywords is None:
            self.keywords = self._extract_keywords()

    def _extract_keywords(self) -> List[str]:
        """Trích xuất từ khóa từ nội dung điều luật."""
        important_terms = [
            "giấy phép hành nghề", "giấy phép hoạt động", "người bệnh",
            "người hành nghề", "cơ sở khám bệnh", "bác sỹ", "y sỹ",
            "điều dưỡng", "hộ sinh", "kỹ thuật y", "lương y",
            "cấp cứu", "hồ sơ bệnh án", "bảo hiểm y tế",
            "đình chỉ hành nghề", "thu hồi giấy phép", "y đức",
            "quyền", "nghĩa vụ", "nghiêm cấm", "điều kiện",
            "chuyên môn kỹ thuật", "hội đồng y khoa", "phạm vi hành nghề",
        ]
        text_lower = self.full_text.lower()
        return [kw for kw in important_terms if kw in text_lower]

    def to_dict(self) -> dict:
        return asdict(self)


# ─── Parser ──────────────────────────────────────────────────────────────────

# Regex patterns
RE_CHAPTER = re.compile(r'^Chương\s+([IVXLCDM]+)\s*$', re.MULTILINE)
RE_ARTICLE = re.compile(r'^(Điều\s+(\d+)\.\s+(.+))$', re.MULTILINE)
RE_SECTION  = re.compile(r'^Mục\s+\d+\.\s+(.+)$', re.MULTILINE)


class LawTextChunker:
    """Chia toàn văn luật thành các chunk theo từng Điều."""

    def __init__(self, file_path: str | Path):
        self.file_path = Path(file_path)

    # ── Public API ───────────────────────────────────────────

    def parse(self) -> List[LawChunk]:
        """Đọc file và trả về danh sách LawChunk."""
        text = self._read_file()
        lines = text.splitlines()

        chunks: List[LawChunk] = []
        state = {
            "chapter_num": "",
            "chapter_title": "",
            "section_title": None,
            "article_num": 0,
            "article_title": "",
            "buffer": [],
        }

        i = 0
        while i < len(lines):
            line = lines[i].rstrip()

            # ── Chương ───────────────────────────────────────
            m_chap = RE_CHAPTER.match(line)
            if m_chap:
                # Lưu chunk cũ nếu có
                if state["article_num"] > 0:
                    chunks.append(self._build_chunk(state))
                    state["buffer"] = []

                state["chapter_num"] = m_chap.group(1)
                # Dòng tiếp theo thường là tên chương (ALL CAPS / đa dòng)
                chapter_title_parts = []
                j = i + 1
                while j < len(lines):
                    next_line = lines[j].strip()
                    if not next_line:
                        j += 1
                        continue
                    # Tên chương: ký tự hoa hoặc có dấu hoa, không phải "Điều" hay "Mục"
                    if RE_ARTICLE.match(next_line) or RE_CHAPTER.match(next_line) or next_line.startswith("Mục "):
                        break
                    chapter_title_parts.append(next_line)
                    j += 1
                    # Tên chương thường 1-3 dòng
                    if len(chapter_title_parts) >= 3:
                        break

                state["chapter_title"] = " ".join(chapter_title_parts).strip()
                state["section_title"] = None
                state["article_num"] = 0
                i = j
                continue

            # ── Mục ──────────────────────────────────────────
            m_sec = RE_SECTION.match(line)
            if m_sec:
                state["section_title"] = m_sec.group(1).strip()
                i += 1
                continue

            # ── Điều ─────────────────────────────────────────
            m_art = RE_ARTICLE.match(line)
            if m_art:
                # Lưu chunk cũ
                if state["article_num"] > 0:
                    chunks.append(self._build_chunk(state))

                state["article_num"] = int(m_art.group(2))
                state["article_title"] = m_art.group(3).strip()
                state["buffer"] = []
                i += 1
                continue

            # ── Nội dung điều ─────────────────────────────────
            if state["article_num"] > 0:
                state["buffer"].append(line)

            i += 1

        # Lưu chunk cuối
        if state["article_num"] > 0:
            chunks.append(self._build_chunk(state))

        logger.info(f"[LawTextChunker] Parsed {len(chunks)} articles from {self.file_path.name}")
        return chunks

    def save(self, chunks: List[LawChunk], output_path: str | Path) -> None:
        """Lưu danh sách chunk ra file JSON."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        data = [c.to_dict() for c in chunks]
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info(f"[LawTextChunker] Saved {len(chunks)} chunks → {output_path}")

    # ── Private ──────────────────────────────────────────────

    def _read_file(self) -> str:
        with open(self.file_path, "r", encoding="utf-8") as f:
            return f.read()

    def _build_chunk(self, state: dict) -> LawChunk:
        content = "\n".join(state["buffer"]).strip()
        header = f"Điều {state['article_num']}. {state['article_title']}"
        chapter_context = f"Chương {state['chapter_num']} - {state['chapter_title']}"
        if state["section_title"]:
            chapter_context += f" > {state['section_title']}"

        # Lặp lại tiêu đề Điều 2 lần để tăng trọng số khi embed
        full_text = (
            f"{header}\n"
            f"{header}\n\n"
            f"[{chapter_context}]\n\n"
            f"{content}"
        )

        return LawChunk(
            id=f"dieu_{state['article_num']}",
            type="law_article",
            chapter_num=state["chapter_num"],
            chapter_title=state["chapter_title"],
            section_title=state["section_title"],
            article_num=state["article_num"],
            article_title=state["article_title"],
            content=content,
            full_text=full_text,
        )


# ─── CLI helper ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    file_path = sys.argv[1] if len(sys.argv) > 1 else "LuatKhamBenhChuaBenh2023.txt"
    chunker = LawTextChunker(file_path)
    chunks = chunker.parse()
    print(f"Tổng số điều: {len(chunks)}")
    for c in chunks[:3]:
        print(f"  - {c.id}: {c.article_title[:60]}")
