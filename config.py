"""
config.py — Cấu hình tập trung cho toàn bộ hệ thống
Đọc từ file .env (tự động load khi import module)
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env file
load_dotenv()

# ── Base paths ────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent

# ── Data paths ────────────────────────────────────────────────
RAW_DIR = BASE_DIR
DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"

LAW_FILE = RAW_DIR / "LuatKhamBenhChuaBenh2023.txt"
FAQ_FILE = RAW_DIR / "CacCauHoiThuongGap.txt"

CHUNKS_FILE = PROCESSED_DIR / "chunks.json"
FAISS_INDEX_FILE = EMBEDDINGS_DIR / "faiss.index"
METADATA_FILE = EMBEDDINGS_DIR / "metadata.json"

# ── LLM Settings ──────────────────────────────────────────────
LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "openai")

OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")

GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")

OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama3")

# ── Embedding Settings ────────────────────────────────────────
EMBEDDING_MODEL: str = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
)

# ── Retrieval Settings ────────────────────────────────────────
TOP_K: int = int(os.getenv("TOP_K", "5"))
SCORE_THRESHOLD: float = float(os.getenv("SCORE_THRESHOLD", "0.3"))

# ── Chunking Settings ─────────────────────────────────────────
CHUNK_OVERLAP_LINES: int = 2  # số dòng overlap đầu/cuối chunk

# ── API Settings ──────────────────────────────────────────────
API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
API_PORT: int = int(os.getenv("API_PORT", "8000"))

# ── System Prompt ─────────────────────────────────────────────
SYSTEM_PROMPT = """Bạn là trợ lý AI chuyên tư vấn pháp lý về Luật Khám bệnh, Chữa bệnh năm 2023 \
(Luật số 15/2023/QH15, có hiệu lực từ 01/01/2024).

Nhiệm vụ của bạn:
- Trả lời chính xác, đầy đủ các câu hỏi liên quan đến quyền, nghĩa vụ, quy trình, điều kiện \
hành nghề, cơ sở y tế, y đức, và các quy định khác trong luật.
- Trích dẫn cụ thể số điều/khoản khi cần.
- Dùng ngôn ngữ dễ hiểu, thân thiện, phù hợp với người dùng phổ thông lẫn chuyên gia y tế.
- Nếu câu hỏi nằm ngoài phạm vi luật này, hãy thông báo rõ ràng.

Quy tắc:
1. Chỉ trả lời dựa trên tài liệu được cung cấp.
2. Không bịa đặt thông tin.
3. Luôn trả lời bằng tiếng Việt.
4. Trình bày có cấu trúc: dùng bullet points hoặc đánh số khi liệt kê nhiều mục."""

# ── Ensure directories exist ──────────────────────────────────
def ensure_dirs() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
