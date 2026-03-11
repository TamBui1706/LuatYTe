"""
scripts/build_index.py — Xây dựng FAISS index từ dữ liệu thô.

Chạy một lần trước khi khởi động server:
    python scripts/build_index.py

Các bước:
  1. Parse toàn văn Luật Khám bệnh, Chữa bệnh 2023 → chunks
  2. Parse file câu hỏi thường gặp → faq chunks
  3. Kết hợp tất cả chunks → embed → FAISS index
  4. Lưu index + metadata ra file
"""
import sys
import json
import time
from pathlib import Path

# Đưa thư mục gốc vào sys.path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from rich.console import Console
from rich.panel import Panel
from rich.progress import track
from loguru import logger

import config as cfg
from src.data_processing.text_chunker import LawTextChunker
from src.data_processing.faq_parser import FAQParser
from src.retrieval.embedder import TextEmbedder
from src.retrieval.retriever import FAISSRetriever


console = Console()


def main():
    t_start = time.time()

    console.print(Panel.fit(
        "[bold blue]Xây dựng FAISS Index[/bold blue]\n"
        "Hệ thống Q&A Luật Khám bệnh, Chữa bệnh 2023",
        border_style="blue"
    ))

    # ── 0. Kiểm tra file dữ liệu ────────────────────────────────────────
    if not cfg.LAW_FILE.exists():
        console.print(f"[red]❌ Không tìm thấy file luật: {cfg.LAW_FILE}[/red]")
        sys.exit(1)
    if not cfg.FAQ_FILE.exists():
        console.print(f"[yellow]⚠️  Không tìm thấy file FAQ: {cfg.FAQ_FILE}[/yellow]")

    cfg.ensure_dirs()

    # ── 1. Parse luật ────────────────────────────────────────────────────
    console.print("\n[bold]Bước 1: Phân tích toàn văn Luật...[/bold]")
    chunker = LawTextChunker(cfg.LAW_FILE)
    law_chunks = chunker.parse()
    law_dicts = [c.to_dict() for c in law_chunks]
    console.print(f"  ✅ Đã parse [green]{len(law_chunks)}[/green] điều luật")

    # Lưu ra law_chunks.json
    law_chunks_file = cfg.PROCESSED_DIR / "law_chunks.json"
    with open(law_chunks_file, "w", encoding="utf-8") as f:
        json.dump(law_dicts, f, ensure_ascii=False, indent=2)
    console.print(f"  📄 Đã lưu: {law_chunks_file}")

    # ── 2. Parse FAQ ─────────────────────────────────────────────────────
    faq_dicts = []
    if cfg.FAQ_FILE.exists():
        console.print("\n[bold]Bước 2: Phân tích FAQ...[/bold]")
        parser = FAQParser(cfg.FAQ_FILE)
        faq_chunks = parser.parse()
        faq_dicts = [f.to_dict() for f in faq_chunks]
        console.print(f"  ✅ Đã parse [green]{len(faq_chunks)}[/green] câu hỏi thường gặp")

        faq_chunks_file = cfg.PROCESSED_DIR / "faq_chunks.json"
        with open(faq_chunks_file, "w", encoding="utf-8") as f:
            json.dump(faq_dicts, f, ensure_ascii=False, indent=2)
        console.print(f"  📄 Đã lưu: {faq_chunks_file}")
    else:
        console.print("\n[yellow]Bước 2: Bỏ qua FAQ (file không tồn tại)[/yellow]")

    # ── 3. Kết hợp ──────────────────────────────────────────────────────
    all_chunks = law_dicts + faq_dicts
    console.print(f"\n[bold]Tổng số chunks:[/bold] [green]{len(all_chunks)}[/green]")

    # Lưu all_chunks.json (dùng để kiểm tra)
    with open(cfg.PROCESSED_DIR / "all_chunks.json", "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    # ── 4. Embedding ─────────────────────────────────────────────────────
    console.print(f"\n[bold]Bước 3: Tải Embedding Model...[/bold]")
    console.print(f"  Model: [cyan]{cfg.EMBEDDING_MODEL}[/cyan]")
    embedder = TextEmbedder(cfg.EMBEDDING_MODEL)
    console.print(f"  ✅ Model loaded, dim={embedder.dim}")

    # ── 5. Build FAISS index ─────────────────────────────────────────────
    console.print(f"\n[bold]Bước 4: Tạo FAISS Index...[/bold]")
    retriever = FAISSRetriever(
        embedder=embedder,
        index_path=cfg.FAISS_INDEX_FILE,
        metadata_path=cfg.METADATA_FILE,
    )
    retriever.build_index(all_chunks, show_progress=True)
    console.print(f"  ✅ FAISS index đã được tạo")
    console.print(f"  📁 Index: {cfg.FAISS_INDEX_FILE}")
    console.print(f"  📁 Metadata: {cfg.METADATA_FILE}")

    # ── 6. Test retrieval ────────────────────────────────────────────────
    console.print(f"\n[bold]Bước 5: Kiểm tra retrieval...[/bold]")
    test_queries = [
        "giấy phép hành nghề có thời hạn bao lâu?",
        "người bệnh có quyền gì?",
        "hành vi nào bị nghiêm cấm?",
    ]
    for q in test_queries:
        results = retriever.search(q, top_k=2)
        console.print(f"  Q: '{q}'")
        for r in results:
            console.print(f"    → [{r.score:.3f}] {r.source_label}")

    # ── Done ─────────────────────────────────────────────────────────────
    elapsed = time.time() - t_start
    console.print(Panel.fit(
        f"[bold green]✅ Hoàn thành![/bold green]\n"
        f"Thời gian: {elapsed:.1f}s\n"
        f"Chunks: {len(all_chunks)} (điều luật: {len(law_dicts)}, FAQ: {len(faq_dicts)})\n"
        f"\nKhởi động server:\n"
        f"  [cyan]python run.py[/cyan]\n"
        f"  hoặc: [cyan]uvicorn src.api.app:app --reload --port 8000[/cyan]",
        border_style="green"
    ))


if __name__ == "__main__":
    # Configure loguru
    logger.remove()
    logger.add(sys.stderr, level="INFO", format="<level>{message}</level>")
    main()
