"""
rag_pipeline.py — Pipeline RAG hoàn chỉnh: Retrieve → Augment → Generate.

Kiến trúc:
  User query
      ↓
  ┌──────────────────────────────────────────┐
  │  TextEmbedder  (query → vector)          │
  └──────────────┬───────────────────────────┘
                 ↓
  ┌──────────────────────────────────────────┐
  │  FAISSRetriever  (vector → top-k chunks) │
  └──────────────┬───────────────────────────┘
                 ↓
  ┌──────────────────────────────────────────┐
  │  AnswerGenerator  (chunks + query → LLM) │
  └──────────────┬───────────────────────────┘
                 ↓
            GenerationResult
"""
from __future__ import annotations

import time
from typing import List, Dict, Any, Optional, Iterator

from loguru import logger

import config as cfg
from src.retrieval.embedder import TextEmbedder
from src.retrieval.retriever import FAISSRetriever, RetrievalResult
from src.generation.answer_generator import AnswerGenerator, GenerationResult


# ─── Pipeline ────────────────────────────────────────────────────────────────

class RAGPipeline:
    """
    Pipeline RAG xử lý câu hỏi về Luật Khám bệnh, Chữa bệnh 2023.

    Khởi tạo bằng cách cung cấp embedder, retriever và generator.
    Thông thường dùng RAGPipeline.from_config() để khởi tạo nhanh.
    """

    def __init__(
        self,
        embedder: TextEmbedder,
        retriever: FAISSRetriever,
        generator: AnswerGenerator,
        top_k: int = cfg.TOP_K,
        score_threshold: float = cfg.SCORE_THRESHOLD,
        use_hybrid: bool = True,
    ):
        self.embedder = embedder
        self.retriever = retriever
        self.generator = generator
        self.top_k = top_k
        self.score_threshold = score_threshold
        self.use_hybrid = use_hybrid

    # ── Factory ──────────────────────────────────────────────

    @classmethod
    def from_config(
        cls,
        llm_provider: Optional[str] = None,
        top_k: Optional[int] = None,
        score_threshold: Optional[float] = None,
        use_hybrid: bool = True,
    ) -> "RAGPipeline":
        """Khởi tạo pipeline từ config (đọc .env)."""
        cfg.ensure_dirs()

        embedder = TextEmbedder(cfg.EMBEDDING_MODEL)
        retriever = FAISSRetriever(
            embedder=embedder,
            index_path=cfg.FAISS_INDEX_FILE,
            metadata_path=cfg.METADATA_FILE,
        )

        # Auto-load index nếu tồn tại
        if cfg.FAISS_INDEX_FILE.exists():
            retriever.load_index()
        else:
            logger.warning(
                "FAISS index chưa được tạo. "
                "Chạy 'python scripts/build_index.py' trước khi dùng."
            )

        generator = AnswerGenerator(provider=llm_provider or cfg.LLM_PROVIDER)

        return cls(
            embedder=embedder,
            retriever=retriever,
            generator=generator,
            top_k=top_k or cfg.TOP_K,
            score_threshold=score_threshold or cfg.SCORE_THRESHOLD,
            use_hybrid=use_hybrid,
        )

    # ── Main API ─────────────────────────────────────────────

    def query(
        self,
        question: str,
        history: Optional[List[Dict[str, str]]] = None,
        filter_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Xử lý câu hỏi và trả về câu trả lời kèm nguồn.

        Args:
            question: câu hỏi người dùng
            history: lịch sử hội thoại [{"role": ..., "content": ...}]
            filter_type: "law_article" | "faq" | None (tìm cả hai)

        Returns:
            dict với keys: answer, sources, retrieval_count, duration_ms
        """
        t0 = time.time()

        if not self.retriever.is_loaded:
            return {
                "answer": (
                    "⚠️ Hệ thống chưa sẵn sàng. "
                    "Vui lòng chạy `python scripts/build_index.py` để khởi tạo CSDL."
                ),
                "sources": [],
                "retrieval_count": 0,
                "duration_ms": 0,
            }

        # ── Retrieval ────────────────────────────────────────
        if self.use_hybrid and filter_type is None:
            retrieval_results = self.retriever.search_hybrid(
                query=question,
                top_k=self.top_k,
            )
        else:
            retrieval_results = self.retriever.search(
                query=question,
                top_k=self.top_k,
                score_threshold=self.score_threshold,
                filter_type=filter_type,
            )

        logger.debug(
            f"[RAGPipeline] Retrieved {len(retrieval_results)} chunks "
            f"for query: '{question[:50]}...'"
        )

        # ── Generation ───────────────────────────────────────
        result: GenerationResult = self.generator.generate(
            query=question,
            retrieval_results=retrieval_results,
            history=history,
        )

        duration_ms = round((time.time() - t0) * 1000)

        return {
            "answer": result.answer,
            "sources": result.sources,
            "retrieval_count": len(retrieval_results),
            "provider": result.provider,
            "model": result.model,
            "duration_ms": duration_ms,
        }

    def stream_query(
        self,
        question: str,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Iterator[str]:
        """
        Stream câu trả lời từng token (dùng với SSE / WebSocket).
        Yield: str (token) hoặc JSON string cho sources ở cuối.
        """
        if not self.retriever.is_loaded:
            yield "⚠️ Hệ thống chưa sẵn sàng."
            return

        retrieval_results = self.retriever.search_hybrid(
            query=question, top_k=self.top_k
        )

        yield from self.generator.stream(
            query=question,
            retrieval_results=retrieval_results,
            history=history,
        )

    # ── Debug / Inspection API ───────────────────────────────

    def retrieve_only(self, question: str, top_k: int = 5) -> List[RetrievalResult]:
        """Chỉ truy xuất, không sinh câu trả lời. Dùng để kiểm tra."""
        if not self.retriever.is_loaded:
            raise RuntimeError("Index chưa được tải.")
        return self.retriever.search_hybrid(query=question, top_k=top_k)

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "embedding_model": cfg.EMBEDDING_MODEL,
            "llm_provider": cfg.LLM_PROVIDER,
            "total_chunks": self.retriever.total_chunks,
            "index_loaded": self.retriever.is_loaded,
            "top_k": self.top_k,
            "use_hybrid": self.use_hybrid,
        }
