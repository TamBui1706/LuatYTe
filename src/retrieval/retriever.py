"""
retriever.py — FAISS-based vector retriever cho hệ thống RAG.

Quy trình:
  1. build_index(chunks)  → tạo và lưu FAISS index + metadata
  2. load_index()          → tải index đã lưu
  3. search(query, top_k)  → trả về top-k chunk liên quan nhất
"""
import json
import numpy as np
import faiss
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

from loguru import logger

from .embedder import TextEmbedder


# ─── Result Model ────────────────────────────────────────────────────────────

class RetrievalResult:
    """Kết quả truy xuất cho một chunk."""
    __slots__ = ("chunk", "score", "rank")

    def __init__(self, chunk: Dict[str, Any], score: float, rank: int):
        self.chunk = chunk
        self.score = score
        self.rank = rank

    @property
    def chunk_type(self) -> str:
        return self.chunk.get("type", "")

    @property
    def source_label(self) -> str:
        if self.chunk_type == "law_article":
            return (
                f"Điều {self.chunk.get('article_num')}. "
                f"{self.chunk.get('article_title', '')} "
                f"(Chương {self.chunk.get('chapter_num')})"
            )
        else:
            return f"FAQ #{self.chunk.get('id', '')}"

    def __repr__(self) -> str:
        return f"RetrievalResult(rank={self.rank}, score={self.score:.3f}, {self.source_label})"


# ─── Retriever ───────────────────────────────────────────────────────────────


class FAISSRetriever:
    """
    FAISS IndexFlatIP (Inner Product = cosine similarity khi vectors đã normalize).
    Lưu metadata (JSON) riêng bên cạnh index.
    """

    def __init__(
        self,
        embedder: TextEmbedder,
        index_path: str | Path,
        metadata_path: str | Path,
    ):
        self.embedder = embedder
        self.index_path = Path(index_path)
        self.metadata_path = Path(metadata_path)
        self.index: Optional[faiss.IndexFlatIP] = None
        self.metadata: List[Dict[str, Any]] = []

    # ── Build ────────────────────────────────────────────────

    def build_index(self, chunks: List[Dict[str, Any]], show_progress: bool = True) -> None:
        """
        Tạo FAISS index từ danh sách chunks.
        Mỗi chunk cần có trường 'full_text' để embed.
        """
        logger.info(f"[FAISSRetriever] Building index for {len(chunks)} chunks …")

        texts = [c["full_text"] for c in chunks]
        embeddings = self.embedder.encode(
            texts, batch_size=32, show_progress=show_progress
        )

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)
        self.metadata = chunks

        # Save
        self._save()
        logger.info(
            f"[FAISSRetriever] Index built: {self.index.ntotal} vectors, dim={dim}"
        )

    # ── Load ─────────────────────────────────────────────────

    def load_index(self) -> None:
        """Tải FAISS index và metadata từ file."""
        if not self.index_path.exists():
            raise FileNotFoundError(
                f"Index không tồn tại: {self.index_path}\n"
                "Hãy chạy: python scripts/build_index.py"
            )
        self.index = faiss.read_index(str(self.index_path))

        with open(self.metadata_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        logger.info(
            f"[FAISSRetriever] Loaded index: {self.index.ntotal} vectors"
        )

    # ── Search ───────────────────────────────────────────────

    def search(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float = 0.0,
        filter_type: Optional[str] = None,   # "law_article" | "faq" | None
    ) -> List[RetrievalResult]:
        """
        Tìm kiếm top-k chunk liên quan nhất với câu hỏi.

        Args:
            query: câu hỏi của người dùng
            top_k: số lượng kết quả trả về
            score_threshold: ngưỡng score tối thiểu (0-1)
            filter_type: lọc theo loại chunk

        Returns:
            List[RetrievalResult] đã sắp xếp theo độ liên quan giảm dần
        """
        if self.index is None:
            self.load_index()

        query_vec = self.embedder.encode_single(query).reshape(1, -1)

        # Lấy nhiều hơn top_k để bù sau khi lọc
        fetch_k = min(top_k * 3, self.index.ntotal)
        scores, indices = self.index.search(query_vec, fetch_k)

        results: List[RetrievalResult] = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx < 0 or score < score_threshold:
                continue
            chunk = self.metadata[idx]
            if filter_type and chunk.get("type") != filter_type:
                continue
            results.append(RetrievalResult(chunk=chunk, score=float(score), rank=rank + 1))
            if len(results) >= top_k:
                break

        return results

    def search_hybrid(
        self,
        query: str,
        top_k: int = 5,
        law_weight: float = 0.6,
        faq_weight: float = 0.4,
    ) -> List[RetrievalResult]:
        """
        Hybrid search: kết hợp kết quả từ law_article và faq.
        law_weight + faq_weight = 1.0
        """
        law_k = max(1, round(top_k * law_weight / (law_weight + faq_weight)))
        faq_k = max(1, top_k - law_k)

        law_results = self.search(query, top_k=law_k * 2, filter_type="law_article")
        faq_results = self.search(query, top_k=faq_k * 2, filter_type="faq")

        # Weighted merge
        for r in law_results:
            r.score *= law_weight
        for r in faq_results:
            r.score *= faq_weight

        merged = sorted(law_results[:law_k] + faq_results[:faq_k],
                        key=lambda r: r.score, reverse=True)
        # Re-rank
        for i, r in enumerate(merged):
            r.rank = i + 1
        return merged[:top_k]

    # ── Stats ────────────────────────────────────────────────

    @property
    def total_chunks(self) -> int:
        return len(self.metadata)

    @property
    def is_loaded(self) -> bool:
        return self.index is not None

    # ── Private ──────────────────────────────────────────────

    def _save(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_path))
        with open(self.metadata_path, "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, ensure_ascii=False, indent=2)
        logger.info(f"[FAISSRetriever] Saved index → {self.index_path}")
        logger.info(f"[FAISSRetriever] Saved metadata → {self.metadata_path}")
