"""
run.py — Entry point: khởi động toàn bộ hệ thống

Cách dùng:
  python run.py            # Chạy server (mặc định port 8000)
  python run.py --build    # Build index rồi chạy server
  python run.py --chat     # Chạy ở chế độ CLI (không cần server)
  python run.py --port 9000
"""
import sys
import argparse
from pathlib import Path

# Ensure root is in path
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from rich.console import Console
from loguru import logger

console = Console()


def build_index():
    from scripts.build_index import main as _build
    _build()


def run_server(host: str, port: int, reload: bool):
    import uvicorn
    console.print(f"\n[bold green]🚀 Khởi động server...[/bold green]")
    console.print(f"  URL: [cyan]http://{host}:{port}[/cyan]")
    console.print(f"  Docs: [cyan]http://{host}:{port}/docs[/cyan]")
    console.print(f"  Press Ctrl+C để dừng\n")
    uvicorn.run(
        "src.api.app:app",
        host=host,
        port=port,
        reload=reload,
        log_level="info",
    )


def run_cli():
    """Chế độ CLI hỏi đáp trực tiếp không cần server."""
    import config as cfg
    from src.pipeline.rag_pipeline import RAGPipeline

    console.print("\n[bold blue]💬 Chế độ CLI — Hỏi đáp Luật Khám bệnh, Chữa bệnh 2023[/bold blue]")
    console.print("Gõ 'exit' hoặc 'quit' để thoát\n")

    if not cfg.FAISS_INDEX_FILE.exists():
        console.print("[red]❌ Index chưa tồn tại. Chạy: python run.py --build[/red]")
        sys.exit(1)

    pipeline = RAGPipeline.from_config()
    history = []

    while True:
        try:
            question = input("Câu hỏi: ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[yellow]Thoát.[/yellow]")
            break

        if not question:
            continue
        if question.lower() in ("exit", "quit", "thoát"):
            console.print("[yellow]Thoát.[/yellow]")
            break

        result = pipeline.query(question, history=history)

        console.print("\n[bold green]Trả lời:[/bold green]")
        console.print(result["answer"])

        if result["sources"]:
            console.print("\n[dim]Nguồn:[/dim]")
            for s in result["sources"]:
                console.print(f"  • {s['label']} ({s.get('score', 0)*100:.0f}%)")

        console.print(f"\n[dim]⏱ {result['duration_ms']}ms | {result['provider']} / {result['model']}[/dim]\n")

        # Update history
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": result["answer"]})


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Hệ thống Q&A Luật Khám bệnh, Chữa bệnh 2023"
    )
    parser.add_argument("--build",  action="store_true", help="Build FAISS index trước khi chạy")
    parser.add_argument("--chat",   action="store_true", help="Chạy chế độ CLI không cần server")
    parser.add_argument("--host",   default="0.0.0.0",   help="Host (mặc định: 0.0.0.0)")
    parser.add_argument("--port",   type=int, default=8000, help="Port (mặc định: 8000)")
    parser.add_argument("--reload", action="store_true", help="Auto-reload khi code thay đổi")
    args = parser.parse_args()

    # Configure logger
    logger.remove()
    logger.add(sys.stderr, level="INFO",
               format="<green>{time:HH:mm:ss}</green> | <level>{message}</level>")

    if args.build:
        build_index()

    if args.chat:
        run_cli()
    else:
        run_server(args.host, args.port, args.reload)


if __name__ == "__main__":
    main()
