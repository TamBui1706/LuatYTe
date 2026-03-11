"""
faq_parser.py — Phân tích file Câu hỏi Thường gặp về Luật Khám bệnh, Chữa bệnh.

Cấu trúc file:
  Nguồn gốc: https://...
  Các câu hỏi thường gặp...

  <Câu hỏi>        ← dòng 1 (câu hỏi)
  <Câu hỏi>        ← dòng 2 (lặp lại câu hỏi)
  Trả lời:
  <Nội dung trả lời>
  [dòng trống]
  <Câu hỏi tiếp theo>
  ...
"""
import re
import json
from pathlib import Path
from dataclasses import dataclass, asdict, field
from typing import List, Optional

from loguru import logger


# ─── Data Model ──────────────────────────────────────────────────────────────

@dataclass
class FAQChunk:
    id: str                   # e.g. "faq_1"
    type: str = "faq"
    question: str = ""
    answer: str = ""
    reference_articles: List[str] = field(default_factory=list)
    full_text: str = ""       # question + answer (dùng để embed)
    source: str = "Câu hỏi thường gặp - Luật Khám bệnh, Chữa bệnh 2023"
    source_url: str = "https://pbgdplthainguyen.gov.vn/index.php/faq/Luat-Kham-benh-chua-benh-nam-2023/"

    def __post_init__(self):
        if not self.full_text:
            self.full_text = f"Câu hỏi: {self.question}\n\nTrả lời:\n{self.answer}"
        if not self.reference_articles:
            self.reference_articles = self._extract_refs()

    def _extract_refs(self) -> List[str]:
        """Trích xuất tham chiếu các Điều/Khoản từ nội dung."""
        pattern = re.compile(
            r'(?:Điều|khoản|điểm)\s+[\d\wa-z]+(?:\s+Điều\s+\d+)?',
            re.IGNORECASE | re.UNICODE
        )
        refs = list(set(pattern.findall(self.answer)))
        return refs[:10]  # giới hạn 10 refs

    def to_dict(self) -> dict:
        return asdict(self)


# ─── Parser ──────────────────────────────────────────────────────────────────

class FAQParser:
    """Phân tích file câu hỏi thường gặp."""

    def __init__(self, file_path: str | Path):
        self.file_path = Path(file_path)

    # ── Public API ───────────────────────────────────────────

    def parse(self) -> List[FAQChunk]:
        """Đọc file và trả về danh sách FAQChunk."""
        text = self._read_file()
        faqs = self._extract_faqs(text)
        logger.info(f"[FAQParser] Parsed {len(faqs)} FAQ entries from {self.file_path.name}")
        return faqs

    def save(self, faqs: List[FAQChunk], output_path: str | Path) -> None:
        """Lưu danh sách FAQ ra file JSON."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        data = [f.to_dict() for f in faqs]
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info(f"[FAQParser] Saved {len(faqs)} FAQs → {output_path}")

    # ── Private ──────────────────────────────────────────────

    def _read_file(self) -> str:
        with open(self.file_path, "r", encoding="utf-8") as f:
            return f.read()

    def _extract_faqs(self, text: str) -> List[FAQChunk]:
        """
        Strategy:
        1. Tìm vị trí bắt đầu bằng "Trả lời:" trong file
        2. Lùi lại để lấy câu hỏi (thường là 1-2 dòng liền trước)
        3. Đọc nội dung trả lời cho đến câu hỏi tiếp theo
        """
        lines = text.splitlines()
        faqs: List[FAQChunk] = []

        # Xác định dòng "Trả lời:"
        answer_indices = [
            i for i, ln in enumerate(lines)
            if ln.strip().lower().startswith("trả lời")
        ]

        for idx, ans_i in enumerate(answer_indices):
            # ── Tìm câu hỏi (ngược lên) ─────────────────────
            question = self._extract_question(lines, ans_i)
            if not question:
                continue

            # ── Tìm nội dung trả lời ─────────────────────────
            end_i = (
                answer_indices[idx + 1] if idx + 1 < len(answer_indices)
                else len(lines)
            )
            # Trả lời bắt đầu từ dòng sau "Trả lời:"
            answer_lines = lines[ans_i + 1 : end_i]
            # Cắt bỏ câu hỏi lặp ở đầu khối trả lời
            answer_lines = self._trim_question_from_answer(answer_lines, question)
            answer = "\n".join(answer_lines).strip()

            if not answer:
                continue

            faq = FAQChunk(
                id=f"faq_{len(faqs) + 1}",
                question=question,
                answer=answer,
            )
            faqs.append(faq)

        return faqs

    def _extract_question(self, lines: list, ans_i: int) -> str:
        """Lấy câu hỏi từ các dòng trước 'Trả lời:'."""
        # Đi ngược từ ans_i - 1, lấy các dòng không rỗng
        question_lines = []
        seen_questions: set = set()

        for i in range(ans_i - 1, max(ans_i - 6, -1), -1):
            line = lines[i].strip()
            if not line:
                continue
            # Bỏ qua dòng giới thiệu tổng quát
            if line.startswith("Nguồn gốc") or line.startswith("Các câu hỏi"):
                break
            # Câu hỏi thường kết thúc bằng "?" hoặc chứa từ vựng pháp lý
            norm = line.lower()
            if norm not in seen_questions:
                question_lines.append(line)
                seen_questions.add(norm)

        if not question_lines:
            return ""

        # Đảo ngược để đúng thứ tự, lấy câu đầu tiên (câu hỏi lặp 1 lần)
        question_lines.reverse()
        # FAQ file có câu hỏi lặp 2 lần; chỉ giữ 1
        unique: List[str] = []
        for q in question_lines:
            if q not in unique:
                unique.append(q)
        return " ".join(unique).strip()

    def _trim_question_from_answer(self, answer_lines: list, question: str) -> list:
        """Xóa những dòng đầu nếu chúng là câu hỏi lặp lại trong phần trả lời."""
        q_short = question[:30].lower().strip() if question else ""
        result = []
        trimming = True
        for ln in answer_lines:
            stripped = ln.strip()
            if trimming and (
                not stripped
                or stripped.lower().startswith(q_short)
                or stripped.lower().startswith("trả lời")
            ):
                continue
            else:
                trimming = False
                result.append(ln)
        return result


# ─── CLI helper ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    file_path = sys.argv[1] if len(sys.argv) > 1 else "CacCauHoiThuongGap.txt"
    parser = FAQParser(file_path)
    faqs = parser.parse()
    print(f"Tổng số FAQ: {len(faqs)}")
    for f in faqs[:3]:
        print(f"  Q: {f.question[:60]}")
        print(f"  A: {f.answer[:80]}...")
        print()
