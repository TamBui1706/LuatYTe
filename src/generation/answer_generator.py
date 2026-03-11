"""
answer_generator.py — Module sinh câu trả lời từ LLM dựa trên context đã truy xuất.

Hỗ trợ 3 provider:
  - openai  : GPT-3.5-turbo / GPT-4 / GPT-4o
  - gemini  : Google Gemini 1.5 Flash/Pro
  - ollama  : LLaMA3, Mistral, Phi3, … (local)
  - none    : Trả về context thô, không dùng LLM (fallback)
"""
from __future__ import annotations

from typing import List, Dict, Any, Optional, Iterator
from dataclasses import dataclass

from loguru import logger

import config as cfg
from src.retrieval.retriever import RetrievalResult


# ─── Prompt Templates ────────────────────────────────────────────────────────

def _build_context_block(results: List[RetrievalResult]) -> str:
    """Tạo khối context từ các kết quả truy xuất."""
    parts = []
    for r in results:
        chunk = r.chunk
        if chunk.get("type") == "law_article":
            header = (
                f"[Nguồn: Điều {chunk.get('article_num')}. "
                f"{chunk.get('article_title', '')} - "
                f"Chương {chunk.get('chapter_num')} - "
                f"{chunk.get('chapter_title', '')}]"
            )
            body = chunk.get("content", "")
        else:
            header = f"[Nguồn: Câu hỏi thường gặp - {chunk.get('id', '')}]"
            body = f"Hỏi: {chunk.get('question', '')}\nĐáp: {chunk.get('answer', '')}"

        parts.append(f"{header}\n{body}")

    return "\n\n---\n\n".join(parts)


def _build_messages(
    system_prompt: str,
    query: str,
    context: str,
    history: Optional[List[Dict[str, str]]] = None,
) -> List[Dict[str, str]]:
    """Tạo danh sách messages theo chuẩn OpenAI chat format."""
    messages = [{"role": "system", "content": system_prompt}]

    if history:
        messages.extend(history[-6:])   # giới hạn 3 lượt hỏi đáp gần nhất

    user_content = (
        f"Dựa vào tài liệu pháp lý sau đây để trả lời câu hỏi:\n\n"
        f"{context}\n\n"
        f"---\n\n"
        f"Câu hỏi: {query}"
    )
    messages.append({"role": "user", "content": user_content})
    return messages


# ─── Generator ───────────────────────────────────────────────────────────────

@dataclass
class GenerationResult:
    answer: str
    provider: str
    model: str
    sources: List[Dict[str, Any]]
    context_used: str

    def to_dict(self) -> dict:
        return {
            "answer": self.answer,
            "provider": self.provider,
            "model": self.model,
            "sources": self.sources,
        }


class AnswerGenerator:
    """Sinh câu trả lời từ LLM với context đã truy xuất."""

    def __init__(
        self,
        provider: Optional[str] = None,
        system_prompt: Optional[str] = None,
    ):
        self.provider = (provider or cfg.LLM_PROVIDER).lower()
        self.system_prompt = system_prompt or cfg.SYSTEM_PROMPT
        self._client = None
        self._init_client()

    # ── Public API ───────────────────────────────────────────

    def generate(
        self,
        query: str,
        retrieval_results: List[RetrievalResult],
        history: Optional[List[Dict[str, str]]] = None,
    ) -> GenerationResult:
        """
        Sinh câu trả lời từ query + retrieved context.
        history: list of {"role": "user"|"assistant", "content": "..."}
        """
        context = _build_context_block(retrieval_results)
        sources = self._build_sources(retrieval_results)

        if not retrieval_results:
            answer = (
                "Xin lỗi, tôi không tìm thấy thông tin liên quan trong Luật Khám bệnh, "
                "Chữa bệnh 2023. Vui lòng thử đặt câu hỏi theo cách khác hoặc tham khảo "
                "trực tiếp văn bản luật."
            )
            return GenerationResult(
                answer=answer,
                provider=self.provider,
                model="none",
                sources=[],
                context_used="",
            )

        messages = _build_messages(self.system_prompt, query, context, history)

        try:
            answer, model = self._call_llm(messages)
        except Exception as e:
            logger.warning(f"[AnswerGenerator] LLM call failed: {e} — falling back to context")
            answer = self._fallback_answer(context, query)
            model = "fallback"

        return GenerationResult(
            answer=answer,
            provider=self.provider,
            model=model,
            sources=sources,
            context_used=context,
        )

    def stream(
        self,
        query: str,
        retrieval_results: List[RetrievalResult],
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Iterator[str]:
        """Stream câu trả lời token-by-token (chỉ hỗ trợ openai & ollama)."""
        context = _build_context_block(retrieval_results)
        messages = _build_messages(self.system_prompt, query, context, history)

        if self.provider == "openai":
            yield from self._stream_openai(messages)
        elif self.provider == "ollama":
            yield from self._stream_ollama(messages)
        else:
            result = self.generate(query, retrieval_results, history)
            yield result.answer

    # ── Private: Client Init ─────────────────────────────────

    def _init_client(self) -> None:
        if self.provider == "openai":
            try:
                from openai import OpenAI
                self._client = OpenAI(api_key=cfg.OPENAI_API_KEY)
                logger.info(f"[AnswerGenerator] Provider: OpenAI ({cfg.OPENAI_MODEL})")
            except ImportError:
                logger.warning("openai package not installed. Falling back to 'none'.")
                self.provider = "none"

        elif self.provider == "gemini":
            try:
                from google import genai
                self._client = genai.Client(api_key=cfg.GEMINI_API_KEY)
                logger.info(f"[AnswerGenerator] Provider: Gemini ({cfg.GEMINI_MODEL})")
            except ImportError:
                logger.warning("google-genai not installed. Falling back to 'none'.")
                self.provider = "none"

        elif self.provider == "ollama":
            logger.info(f"[AnswerGenerator] Provider: Ollama ({cfg.OLLAMA_MODEL}) @ {cfg.OLLAMA_BASE_URL}")

        else:
            logger.warning("[AnswerGenerator] Provider: none (no LLM, returning context only)")
            self.provider = "none"

    # ── Private: LLM calls ──────────────────────────────────

    def _call_llm(self, messages: List[Dict]) -> tuple[str, str]:
        """Returns (answer_text, model_name)."""
        if self.provider == "openai":
            return self._call_openai(messages)
        elif self.provider == "gemini":
            return self._call_gemini(messages)
        elif self.provider == "ollama":
            return self._call_ollama(messages)
        else:
            return self._fallback_answer("", ""), "none"

    def _call_openai(self, messages: List[Dict]) -> tuple[str, str]:
        response = self._client.chat.completions.create(
            model=cfg.OPENAI_MODEL,
            messages=messages,
            temperature=0.3,
            max_tokens=1500,
        )
        answer = response.choices[0].message.content.strip()
        return answer, cfg.OPENAI_MODEL

    def _call_gemini(self, messages: List[Dict]) -> tuple[str, str]:
        import time
        from google.genai import types
        # Convert OpenAI format → Gemini format
        parts = []
        for m in messages:
            if m["role"] == "system":
                parts.append(f"[System]\n{m['content']}\n")
            elif m["role"] == "user":
                parts.append(f"[User]\n{m['content']}\n")
            elif m["role"] == "assistant":
                parts.append(f"[Assistant]\n{m['content']}\n")
        prompt = "\n".join(parts)

        import re as _re

        last_exc: Exception = RuntimeError("No attempts made")
        for attempt in range(4):
            try:
                response = self._client.models.generate_content(
                    model=cfg.GEMINI_MODEL,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.3,
                        max_output_tokens=1500,
                    ),
                )
                return response.text.strip(), cfg.GEMINI_MODEL
            except Exception as e:
                last_exc = e
                err_str = str(e)

                if "503" in err_str or "UNAVAILABLE" in err_str:
                    # Server tạm quá tải — retry với backoff
                    if attempt < 3:
                        wait = 5 * (attempt + 1)
                        logger.info(f"[AnswerGenerator] Gemini 503, retry {attempt+1}/3 sau {wait}s…")
                        time.sleep(wait)
                        continue
                elif "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    # Trích xuất retry delay từ thông báo lỗi
                    m = _re.search(r'retry in (\d+(?:\.\d+)?)s', err_str)
                    delay = float(m.group(1)) if m else 999
                    # Chỉ retry nếu là rate limit theo phút (delay <= 90s)
                    # Daily quota (delay lớn) → fail fast
                    if delay <= 90 and attempt < 2:
                        logger.info(f"[AnswerGenerator] Gemini 429 (rate limit), retry sau {delay:.0f}s…")
                        time.sleep(delay + 1)
                        continue
                    else:
                        logger.warning("[AnswerGenerator] Gemini 429 (daily quota exhausted), không retry")
                raise
        raise last_exc

    def _call_ollama(self, messages: List[Dict]) -> tuple[str, str]:
        import httpx
        payload = {
            "model": cfg.OLLAMA_MODEL,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0.3},
        }
        resp = httpx.post(
            f"{cfg.OLLAMA_BASE_URL}/api/chat",
            json=payload,
            timeout=120.0,
        )
        resp.raise_for_status()
        answer = resp.json()["message"]["content"].strip()
        return answer, cfg.OLLAMA_MODEL

    def _stream_openai(self, messages: List[Dict]) -> Iterator[str]:
        stream = self._client.chat.completions.create(
            model=cfg.OPENAI_MODEL,
            messages=messages,
            temperature=0.3,
            max_tokens=1500,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta

    def _stream_ollama(self, messages: List[Dict]) -> Iterator[str]:
        import httpx
        payload = {
            "model": cfg.OLLAMA_MODEL,
            "messages": messages,
            "stream": True,
            "options": {"temperature": 0.3},
        }
        with httpx.stream("POST", f"{cfg.OLLAMA_BASE_URL}/api/chat",
                          json=payload, timeout=120.0) as resp:
            import json as _json
            for line in resp.iter_lines():
                if line:
                    data = _json.loads(line)
                    token = data.get("message", {}).get("content", "")
                    if token:
                        yield token

    # ── Private: Fallback ────────────────────────────────────

    @staticmethod
    def _fallback_answer(context: str, query: str) -> str:
        """Trả về context có định dạng khi LLM không khả dụng."""
        if not context:
            return "Xin lỗi, không tìm thấy thông tin liên quan trong Luật Khám bệnh, Chữa bệnh 2023."

        # Tách từng đoạn nguồn và format gọn
        sections = [s.strip() for s in context.split("\n\n---\n\n") if s.strip()]
        lines = ["**Thông tin từ Luật Khám bệnh, Chữa bệnh 2023:**\n"]
        for sec in sections:
            # Tách header [Nguồn: ...] ra riêng nếu có
            if sec.startswith("["):
                end = sec.find("]")
                if end != -1:
                    header = sec[:end+1]
                    body = sec[end+1:].strip()
                    lines.append(f"{header}\n{body}")
                    continue
            lines.append(sec)
        return "\n\n".join(lines)

    # ── Private: Sources ─────────────────────────────────────

    @staticmethod
    def _build_sources(results: List[RetrievalResult]) -> List[Dict[str, Any]]:
        sources = []
        for r in results:
            chunk = r.chunk
            if chunk.get("type") == "law_article":
                sources.append({
                    "type": "law_article",
                    "label": f"Điều {chunk.get('article_num')}. {chunk.get('article_title', '')}",
                    "chapter": f"Chương {chunk.get('chapter_num')} - {chunk.get('chapter_title', '')}",
                    "article_num": chunk.get("article_num"),
                    "score": round(r.score, 3),
                    "source_url": chunk.get("source_url", ""),
                })
            else:
                sources.append({
                    "type": "faq",
                    "label": chunk.get("question", "")[:80],
                    "score": round(r.score, 3),
                    "source_url": chunk.get("source_url", ""),
                })
        return sources
