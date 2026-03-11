# Hệ thống Truy xuất và Hỏi đáp về Luật Khám bệnh, Chữa bệnh

> **Đồ án Trí tuệ Nhân tạo** — Xây dựng hệ thống RAG (Retrieval-Augmented Generation) để hỏi đáp pháp lý về Luật số 15/2023/QH15.

---

## 📋 Giới thiệu

Hệ thống cho phép người dùng đặt câu hỏi bằng tiếng Việt về **Luật Khám bệnh, Chữa bệnh 2023** và nhận câu trả lời chính xác kèm trích dẫn điều luật cụ thể — hoạt động như một "luật sư AI" chuyên ngành y tế.

### Nguồn dữ liệu
| File | Nguồn | Nội dung |
|------|--------|----------|
| `LuatKhamBenhChuaBenh2023.txt` | [thuvienphapluat.vn](https://thuvienphapluat.vn/van-ban/The-thao-Y-te/Luat-15-2023-QH15-kham-benh-chua-benh-372143.aspx) | Toàn văn Luật 15/2023/QH15 (12 chương, 121 điều) |
| `CacCauHoiThuongGap.txt` | [pbgdplthainguyen.gov.vn](https://pbgdplthainguyen.gov.vn/index.php/faq/Luat-Kham-benh-chua-benh-nam-2023/) | 60+ câu hỏi thường gặp kèm trả lời |

---

## ⚙️ Kiến trúc hệ thống (RAG)

```
Câu hỏi người dùng
       │
       ▼
┌─────────────────────────────────────────────┐
│  TextEmbedder                               │
│  (sentence-transformers, Tiếng Việt)        │
│  → Vector 768 chiều                         │
└──────────────────┬──────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────┐
│  FAISSRetriever  (IndexFlatIP)              │
│  Hybrid Search: law_article (60%) +         │
│                 faq (40%)                   │
│  → Top-5 chunks liên quan nhất              │
└──────────────────┬──────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────┐
│  AnswerGenerator (LLM)                      │
│  Prompt = System + Context + Query          │
│  Hỗ trợ: OpenAI / Gemini / Ollama           │
│  → Câu trả lời + Trích dẫn nguồn            │
└─────────────────────────────────────────────┘
```

### Tech Stack
| Thành phần | Công nghệ |
|------------|-----------|
| **Backend API** | FastAPI + Uvicorn |
| **Embedding** | sentence-transformers (`paraphrase-multilingual-mpnet-base-v2`) |
| **Vector DB** | FAISS (IndexFlatIP, cosine similarity) |
| **LLM** | OpenAI GPT / Google Gemini / Ollama (local) |
| **Frontend** | HTML5 + CSS3 + Vanilla JS |
| **Language** | Python 3.10+ |

---

## 🗂️ Cấu trúc Project

```
Project2/
├── LuatKhamBenhChuaBenh2023.txt    ← Dữ liệu luật gốc
├── CacCauHoiThuongGap.txt          ← Dữ liệu FAQ gốc
├── requirements.txt                ← Dependencies
├── .env.example                    ← Mẫu cấu hình
├── config.py                       ← Cấu hình tập trung
├── run.py                          ← Entry point
│
├── src/
│   ├── data_processing/
│   │   ├── text_chunker.py         ← Parse toàn văn luật → chunks
│   │   └── faq_parser.py           ← Parse FAQ → Q&A pairs
│   │
│   ├── retrieval/
│   │   ├── embedder.py             ← SentenceTransformer wrapper
│   │   └── retriever.py            ← FAISS search + hybrid retrieval
│   │
│   ├── generation/
│   │   └── answer_generator.py     ← LLM integration (OpenAI/Gemini/Ollama)
│   │
│   ├── pipeline/
│   │   └── rag_pipeline.py         ← Orchestration Retrieve→Augment→Generate
│   │
│   └── api/
│       └── app.py                  ← FastAPI endpoints
│
├── frontend/
│   ├── index.html                  ← Web UI (chat + tra cứu)
│   ├── style.css                   ← Giao diện responsive
│   └── app.js                      ← Logic frontend
│
├── scripts/
│   └── build_index.py              ← Xây dựng FAISS index
│
└── data/
    ├── processed/                  ← Chunks JSON (tự động tạo)
    └── embeddings/                 ← FAISS index + metadata (tự động tạo)
```

---

## 🚀 Hướng dẫn Cài đặt và Chạy

### 1. Cài đặt dependencies

```bash
# Tạo virtual environment (khuyến nghị)
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate  # Linux/Mac

# Cài đặt packages
pip install -r requirements.txt
```

### 2. Cấu hình LLM

```bash
# Copy file cấu hình mẫu
copy .env.example .env

# Chỉnh sửa .env:
# - Chọn provider: openai / gemini / ollama
# - Điền API key tương ứng
```

**Lựa chọn LLM:**

| Provider | Ưu điểm | Cách dùng |
|----------|---------|-----------|
| **OpenAI** | Chất lượng cao nhất | Cần API key, tính phí |
| **Gemini** | Miễn phí (có hạn mức) | Google AI Studio API key |
| **Ollama** | Hoàn toàn offline, miễn phí | Cài [Ollama](https://ollama.ai) + `ollama pull llama3` |

### 3. Build FAISS Index (chạy một lần)

```bash
python scripts/build_index.py
```

Quá trình này:
- Parse 121 điều luật → 121 law chunks
- Parse 60+ FAQ → faq chunks  
- Embed tất cả bằng `sentence-transformers`
- Lưu vào `data/embeddings/faiss.index`
- Thời gian: ~2-5 phút (tùy máy)

### 4. Khởi động server

```bash
# Cách 1: Dùng run.py
python run.py

# Cách 2: Trực tiếp uvicorn (với auto-reload)
uvicorn src.api.app:app --reload --port 8000

# Build + chạy cùng lúc
python run.py --build

# Chạy CLI (không cần server)
python run.py --chat
```

Mở trình duyệt: **http://localhost:8000**

---

## 📡 API Reference

| Method | Endpoint | Mô tả |
|--------|----------|-------|
| `POST` | `/chat` | Hỏi đáp (JSON) |
| `GET` | `/chat/stream` | Stream câu trả lời (SSE) |
| `GET` | `/articles` | Danh sách điều luật |
| `GET` | `/articles/{num}` | Chi tiết điều luật |
| `GET` | `/faqs` | Danh sách FAQ |
| `GET` | `/stats` | Thống kê dataset |
| `GET` | `/health` | Health check |
| `GET` | `/docs` | Swagger UI |

### Ví dụ gọi API

```bash
# Hỏi đáp
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "Giấy phép hành nghề có thời hạn bao lâu?"}'

# Tra cứu điều 27
curl http://localhost:8000/articles/27

# Tìm kiếm theo từ khóa
curl "http://localhost:8000/articles?search=giấy+phép"
```

---

## 📚 Phân tích Dataset

### Luật số 15/2023/QH15 — Cấu trúc 12 Chương

| Chương | Tên | Số Điều |
|--------|-----|---------|
| I | Những quy định chung | 8 điều |
| II | Quyền, nghĩa vụ của người bệnh | 10 điều |
| III | Người hành nghề khám bệnh, chữa bệnh | ~22 điều |
| IV | Cơ sở khám bệnh, chữa bệnh | ~20 điều |
| V | Chuyên môn kỹ thuật trong KCB | ~20 điều |
| VI | Y học cổ truyền & y học hiện đại | ~6 điều |
| VII | KCB nhân đạo, không vì lợi nhuận | ~5 điều |
| VIII | Kỹ thuật mới, thử nghiệm lâm sàng | ~5 điều |
| IX | Sai sót chuyên môn kỹ thuật | ~4 điều |
| X | Điều kiện bảo đảm hoạt động KCB | ~10 điều |
| XI | Huy động nguồn lực (thiên tai, dịch) | ~5 điều |
| XII | Điều khoản thi hành | ~6 điều |

### Các điểm nổi bật của Luật
- **Giấy phép hành nghề**: Hiệu lực 5 năm, 1 người 1 giấy phép tại 1 thời điểm
- **10 chức danh** phải có giấy phép hành nghề (Điều 26)
- **21 hành vi bị nghiêm cấm** (Điều 7)
- **Lộ trình kiểm tra năng lực**: Bác sỹ (2027), Y sỹ/Điều dưỡng (2028), Kỹ thuật y (2029)
- **Hội đồng Y khoa Quốc gia**: Tổ chức đánh giá độc lập năng lực hành nghề
- **KCB từ xa**: Lần đầu được luật hóa chính thức

---

## 🔬 Nguyên lý RAG (Retrieval-Augmented Generation)

```
User Query → Embedding → FAISS Search → Top-K Chunks
                                              │
                                              ▼
                              System Prompt + Context + Query
                                              │
                                              ▼ LLM
                                        Câu trả lời
                                    + Trích dẫn nguồn
```

**Hybrid Search Strategy:**
- **Dense Retrieval** (FAISS) + **Chunk Weighting** (law 60% + faq 40%)
- Sử dụng cosine similarity sau khi normalize embeddings (IndexFlatIP)
- Top-K = 5 chunks mặc định (configurable)

---

## 🎯 Tính năng hệ thống

1. **Hỏi đáp tự nhiên** — Đặt câu hỏi bằng tiếng Việt thông thường
2. **Trích dẫn chính xác** — Hiển thị điều luật/FAQ nguồn với điểm relevance
3. **Tra cứu điều luật** — Browser toàn bộ 121 điều, tìm kiếm, lọc theo chương
4. **FAQ thường gặp** — 60+ câu hỏi có sẵn, có thể tìm kiếm
5. **Hội thoại đa lượt** — Lưu lịch sử hội thoại trong phiên làm việc
6. **Streaming** — Câu trả lời xuất hiện từng từ (SSE)
7. **Responsive** — Hoạt động tốt trên mobile
8. **Multi-LLM** — Hỗ trợ OpenAI, Gemini, Ollama (local)

---

## 📊 Đánh giá & Mở rộng

### Metrics đề xuất cho báo cáo
- **Retrieval**: Precision@K, Recall@K, MRR (Mean Reciprocal Rank)
- **Generation**: ROUGE-L, BERTScore, Human evaluation
- **E2E**: Answer Accuracy trên bộ test câu hỏi

### Hướng mở rộng
- Thêm BM25 (keyword) kết hợp dense retrieval → Hybrid BM25+FAISS
- Fine-tune embedding model trên corpus luật tiếng Việt
- Thêm cache Redis cho câu hỏi thường gặp
- Triển khai Docker + Nginx cho production

---

*Luật số 15/2023/QH15 — Luật Khám bệnh, Chữa bệnh — Quốc hội Việt Nam, ngày 09/01/2023, hiệu lực 01/01/2024*
