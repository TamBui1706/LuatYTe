"""
app.py — FastAPI application cho hệ thống Q&A Luật Khám bệnh, Chữa bệnh.

Endpoints:
  GET  /             → Phục vụ web frontend
  GET  /health       → Health check + stats
  POST /chat         → Chat API (non-streaming)
  GET  /chat/stream  → Chat API (SSE streaming)
  GET  /articles     → Danh sách điều luật
  GET  /articles/{num} → Chi tiết một điều luật
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from loguru import logger

import config as cfg
from src.pipeline.rag_pipeline import RAGPipeline


# ─── App Init ────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Hệ thống Q&A Luật Khám bệnh, Chữa bệnh 2023",
    description=(
        "API truy xuất và hỏi đáp về Luật số 15/2023/QH15 "
        "sử dụng kiến trúc RAG (Retrieval Augmented Generation)."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static frontend
FRONTEND_DIR = Path(__file__).parent.parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

# ─── Singleton Pipeline ──────────────────────────────────────────────────────

_pipeline: Optional[RAGPipeline] = None


def get_pipeline() -> RAGPipeline:
    global _pipeline
    if _pipeline is None:
        logger.info("[API] Initializing RAG pipeline …")
        _pipeline = RAGPipeline.from_config()
    return _pipeline


# ─── Schemas ─────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000,
                          description="Câu hỏi của người dùng")
    history: Optional[List[Dict[str, str]]] = Field(
        default=None,
        description="Lịch sử hội thoại [{role: user|assistant, content: ...}]"
    )
    filter_type: Optional[str] = Field(
        default=None,
        description="Lọc nguồn: 'law_article' | 'faq' | null (mặc định: cả hai)"
    )
    top_k: Optional[int] = Field(
        default=None, ge=1, le=20,
        description="Số lượng chunk tìm kiếm (mặc định theo config)"
    )


class ChatResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]]
    retrieval_count: int
    provider: str
    model: str
    duration_ms: int


# ─── Routes ──────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def serve_frontend():
    """Phục vụ trang web frontend."""
    index_html = FRONTEND_DIR / "index.html"
    if index_html.exists():
        return HTMLResponse(content=index_html.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>Frontend not found. Check /docs for API.</h1>")


@app.get("/health", summary="Health check")
async def health():
    """Kiểm tra trạng thái hệ thống."""
    pipeline = get_pipeline()
    return {
        "status": "ok" if pipeline.retriever.is_loaded else "index_not_built",
        "stats": pipeline.stats,
        "index_path": str(cfg.FAISS_INDEX_FILE),
        "index_exists": cfg.FAISS_INDEX_FILE.exists(),
    }


@app.post("/chat", response_model=ChatResponse, summary="Hỏi đáp về luật")
async def chat(req: ChatRequest):
    """
    **Hỏi đáp về Luật Khám bệnh, Chữa bệnh 2023.**

    Gửi câu hỏi và nhận câu trả lời kèm trích dẫn điều luật.
    """
    pipeline = get_pipeline()

    # Override top_k nếu được chỉ định trong request
    original_top_k = pipeline.top_k
    if req.top_k:
        pipeline.top_k = req.top_k

    result = pipeline.query(
        question=req.question,
        history=req.history,
        filter_type=req.filter_type,
    )

    pipeline.top_k = original_top_k  # restore

    return ChatResponse(**result)


@app.get("/chat/stream", summary="Stream câu trả lời (SSE)")
async def chat_stream(
    question: str = Query(..., min_length=3, description="Câu hỏi"),
):
    """
    **Stream câu trả lời từng token** qua Server-Sent Events (SSE).
    Dùng `EventSource` trên client hoặc `curl --no-buffer`.
    """
    pipeline = get_pipeline()

    def event_generator():
        for token in pipeline.stream_query(question):
            yield f"data: {json.dumps({'token': token}, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/articles", summary="Danh sách tóm tắt các điều luật")
async def list_articles(
    chapter: Optional[str] = Query(None, description="Lọc theo chương (I, II, ...)"),
    search: Optional[str] = Query(None, description="Tìm kiếm theo tên điều"),
):
    """Trả về danh sách tóm tắt tất cả các điều luật."""
    if not cfg.METADATA_FILE.exists():
        raise HTTPException(status_code=503, detail="Index chưa được tạo.")

    with open(cfg.METADATA_FILE, "r", encoding="utf-8") as f:
        all_chunks = json.load(f)

    law_chunks = [c for c in all_chunks if c.get("type") == "law_article"]

    if chapter:
        law_chunks = [c for c in law_chunks if c.get("chapter_num") == chapter.upper()]

    if search:
        search_lower = search.lower()
        law_chunks = [
            c for c in law_chunks
            if search_lower in c.get("article_title", "").lower()
            or search_lower in c.get("content", "").lower()
        ]

    summaries = [
        {
            "id": c["id"],
            "article_num": c["article_num"],
            "article_title": c["article_title"],
            "chapter_num": c["chapter_num"],
            "chapter_title": c["chapter_title"],
            "section_title": c.get("section_title"),
            "keywords": c.get("keywords", []),
            "content_preview": c.get("content", "")[:200] + "…",
        }
        for c in law_chunks
    ]

    return {"total": len(summaries), "articles": summaries}


@app.get("/articles/{article_num}", summary="Chi tiết một điều luật")
async def get_article(article_num: int):
    """Lấy toàn bộ nội dung của một điều luật theo số điều."""
    if not cfg.METADATA_FILE.exists():
        raise HTTPException(status_code=503, detail="Index chưa được tạo.")

    with open(cfg.METADATA_FILE, "r", encoding="utf-8") as f:
        all_chunks = json.load(f)

    article = next(
        (c for c in all_chunks
         if c.get("type") == "law_article" and c.get("article_num") == article_num),
        None,
    )

    if not article:
        raise HTTPException(
            status_code=404,
            detail=f"Không tìm thấy Điều {article_num}."
        )

    return article


@app.get("/faqs", summary="Danh sách câu hỏi thường gặp")
async def list_faqs(
    search: Optional[str] = Query(None, description="Tìm kiếm trong câu hỏi"),
    limit: int = Query(20, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    """Trả về danh sách các câu hỏi thường gặp."""
    if not cfg.METADATA_FILE.exists():
        raise HTTPException(status_code=503, detail="Index chưa được tạo.")

    with open(cfg.METADATA_FILE, "r", encoding="utf-8") as f:
        all_chunks = json.load(f)

    faq_chunks = [c for c in all_chunks if c.get("type") == "faq"]

    if search:
        search_lower = search.lower()
        faq_chunks = [
            c for c in faq_chunks
            if search_lower in c.get("question", "").lower()
            or search_lower in c.get("answer", "").lower()
        ]

    total = len(faq_chunks)
    page = faq_chunks[offset : offset + limit]

    return {
        "total": total,
        "offset": offset,
        "limit": limit,
        "faqs": [
            {
                "id": c["id"],
                "question": c["question"],
                "answer_preview": c.get("answer", "")[:300] + "…",
                "reference_articles": c.get("reference_articles", []),
            }
            for c in page
        ],
    }


@app.get("/stats", summary="Thống kê dataset")
async def dataset_stats():
    """Thống kê về dataset luật."""
    if not cfg.METADATA_FILE.exists():
        raise HTTPException(status_code=503, detail="Index chưa được tạo.")

    with open(cfg.METADATA_FILE, "r", encoding="utf-8") as f:
        all_chunks = json.load(f)

    law_chunks = [c for c in all_chunks if c.get("type") == "law_article"]
    faq_chunks = [c for c in all_chunks if c.get("type") == "faq"]

    chapters: Dict[str, int] = {}
    for c in law_chunks:
        ch = f"Chương {c.get('chapter_num')} - {c.get('chapter_title', '')}"
        chapters[ch] = chapters.get(ch, 0) + 1

    return {
        "total_chunks": len(all_chunks),
        "law_articles": len(law_chunks),
        "faq_entries": len(faq_chunks),
        "chapters": chapters,
        "law_source": "Luật số 15/2023/QH15 – có hiệu lực 01/01/2024",
        "faq_source": "pbgdplthainguyen.gov.vn",
    }
