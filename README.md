# Tra cứu thông minh dựa trên tài liệu nội bộ thông qua RAG (PBL5)

Trần Duy Đang, lớp 22DT4, Trường Đại học Bách khoa - Đại học Đà Nẵng. GVHD: TS. Hồ Phước Tiến.

Hệ thống hỏi đáp tiếng Việt trên tài liệu PDF/DOCX/TXT. Mỗi câu trả lời có trích dẫn (tên tệp, số trang, mục hoặc Điều luật). Khi tài liệu không có thông tin, hệ thống từ chối thay vì đoán. Phần tìm đoạn liên quan chạy hoàn toàn trên máy. Phần viết câu trả lời dùng Gemini API hoặc mô hình chạy trên máy qua Ollama, nên có thể chạy không cần mạng.

## 1. Quy trình

```
Nạp tài liệu (chạy một lần, ingest.py):
PDF -> loader (làm sạch) -> chunker (800 ký tự, gối 150) -> bge-m3 (vector 1024 chiều) -> ChromaDB

Hỏi đáp (mỗi câu hỏi, api.py / ask.py):
câu hỏi -> mở rộng viết tắt, tách ý -> vector + BM25 trộn bằng RRF (20 ứng viên)
        -> bge-reranker-v2-m3 (giữ 5 đoạn, ngưỡng 0,15) -> thêm đoạn liền kề
        -> LLM (Gemini hoặc Ollama) -> câu trả lời có trích dẫn [n]
```

## 2. Kết quả chính

Bộ 59 câu hỏi có đáp án đối chiếu trên PDF gốc (`eval/eval_set.json`). Mỗi cấu hình chỉ thêm một bước so với cấu hình trước.

| Cấu hình | Đáp án trong ngữ cảnh (51 câu) | Hit@5 | MRR |
|---|---|---|---|
| B0 RAG cơ bản (PDF thô, cắt cố định, chỉ vector) | 40/51 | 78% | 0,677 |
| B1 + làm sạch PDF, cắt theo mục | 39/51 | 76% | 0,632 |
| B2 + xử lý câu hỏi, đoạn liền kề | 44/51 | 80% | 0,634 |
| B3 + reranker | 48/51 | 86% | 0,682 |
| B4 + BM25 (cấu hình cuối) | **51/51** | **94%** | **0,750** |

Chất lượng câu trả lời (chấm tự động theo từ khóa và trích dẫn, các câu trượt được đọc lại bằng tay):

| Mô hình | Chạy ở đâu | Đạt tự động | Sai thật khi đọc lại |
|---|---|---|---|
| gemma4:12b | trên máy | 58/59 | 0 |
| qwen3.5:9b | trên máy | 55/59 | 1 |
| gemini-3.6-flash | máy chủ Google | 52/54 (chỉ chạy được 54 câu do giới hạn lượt) | 0 |

Sáu câu ngoài tài liệu đều bị từ chối trước khi gọi mô hình ngôn ngữ (đo trên ba tài liệu đầu). Chi tiết và nhận xét nằm trong báo cáo.

## 3. Cài đặt

Yêu cầu: Windows, Python 3.11-3.13, GPU NVIDIA (đã thử trên RTX 3060 12 GB). Không có GPU vẫn chạy nhưng chậm.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
copy .env.example .env
```

Mở `.env`, dán key Gemini (lấy tại https://aistudio.google.com/apikey) vào `GEMINI_API_KEY=`. Không đưa file `.env` lên GitHub. Lần chạy đầu sẽ tải bge-m3 (khoảng 2,3 GB) và bge-reranker-v2-m3 (khoảng 2,2 GB).

Muốn chạy hoàn toàn trên máy: cài Ollama (https://ollama.com/download), chạy `ollama pull gemma4:12b` và `ollama pull qwen3.5:9b`, rồi đặt `LLM_PROVIDER=ollama` trong `.env`. Trang web cũng có ô chọn mô hình trả lời cho từng câu hỏi.

## 4. Sử dụng

Thư mục `data/documents/` để trống trong repo. Bỏ các tệp PDF/DOCX/TXT của bạn vào đó rồi nạp:

```powershell
python ingest.py --reset          # nạp lại từ đầu
python ask.py "câu hỏi"           # hỏi trong terminal (thêm --debug để xem các đoạn được lấy)
uvicorn api:app                   # giao diện web: http://127.0.0.1:8000
```

Bộ tài liệu thử nghiệm gồm 4 tệp: Bộ luật Hình sự 2015 (`Criminal_Law_2015.pdf`), Sách trắng doanh nghiệp Việt Nam 2019 (`DoanhNghiepVN_2019.pdf`), báo cáo Tổng quan và phân tích chính sách bảo hiểm xã hội (`baocao_chinhsach_bhxh.pdf`) và Luật sửa đổi, bổ sung một số điều của Luật Quy hoạch đô thị và nông thôn (`luat.pdf`). Các tệp này không đưa vào repo.

Giao diện web không có xác thực và cho phép tải tài liệu lên, nên chỉ chạy trên máy cá nhân, không mở ra Internet.

## 5. Các biến cấu hình chính (`.env`)

| Biến | Giá trị trong `.env.example` | Ý nghĩa |
|---|---|---|
| `LLM_PROVIDER` | gemini | `gemini` (đám mây) hoặc `ollama` (chạy trên máy) |
| `OLLAMA_MODEL`, `OLLAMA_MODELS` | gemma4:12b; gemma4:12b,qwen3.5:9b | Mô hình mặc định và danh sách trong ô chọn |
| `OLLAMA_NUM_CTX` | 8192 | Cửa sổ ngữ cảnh. Không để mặc định của Ollama vì nó cắt bớt lời nhắc mà không báo |
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | 800, 150 | Độ dài đoạn và phần gối đầu (ký tự) |
| `TOP_K` | 5 | Số đoạn giữ lại sau khi xếp hạng lại |
| `RERANK_CANDIDATES` | 20 | Số ứng viên đưa vào reranker |
| `RERANK_MIN_SCORE` | 0.15 | Ngưỡng từ chối. Không đoạn nào đạt thì trả lời "không tìm thấy" mà không gọi mô hình ngôn ngữ |
| `HYBRID_ENABLED`, `RRF_K` | 1, 60 | Bật BM25 và hằng số RRF |

Mọi tham số còn lại và giá trị mặc định nằm trong `src/config.py`.

## 6. Cấu trúc thư mục

```
api.py, ask.py, ingest.py   giao diện web (FastAPI), hỏi trong terminal, nạp tài liệu
web/index.html              giao diện web
src/
  config.py                 mọi tham số, đọc từ .env
  loader.py                 đọc PDF/DOCX, làm sạch (header, mục lục, bảng thành Markdown)
  chunker.py                cắt đoạn theo mục, gắn đường dẫn mục
  embedder.py               bge-m3
  vector_store.py           ChromaDB (cosine, HNSW)
  query_expansion.py        viết đầy đủ từ viết tắt
  lexical.py                BM25
  retriever.py              tách ý, vector + BM25 + RRF, rerank, đoạn liền kề
  reranker.py               bge-reranker-v2-m3
  generator.py              lời nhắc, trích dẫn, bộ nhớ đệm, chọn Gemini hoặc Ollama
  llm_ollama.py             gọi Ollama
  answer_cache.py           lưu câu trả lời
  ingestor.py               nạp tệp tải lên từ web
eval/                       bộ câu hỏi, script đánh giá và kết quả (xem eval/README.md)
```

## 7. Chạy lại đánh giá

Cần nạp đủ 4 tài liệu trước.

```powershell
python eval/check_set.py          # kiểm tra đáp án chuẩn khớp tài liệu đã nạp
python eval/run_compare.py        # so sánh các cấu hình truy hồi (mất 15-30 phút)
python eval/eval_answers.py --provider ollama --ollama-model gemma4:12b --limit 100
python eval/eval_answers.py --compare
python eval/demo_embedding.py     # minh họa token, vector 1024 chiều và cosine
```

Kết quả đã chạy sẵn nằm trong `eval/results/`.

## 8. Hạn chế

- Bộ câu hỏi nhỏ (59 câu) và được dùng cả để chọn cấu hình, nên chênh 1-2 câu có thể chỉ là nhiễu.
- Điểm câu trả lời là chấm tự động theo từ khóa, mới đọc lại các câu bị chấm trượt.
- Chưa đọc được PDF dạng ảnh quét (chưa có OCR). Mỗi câu hỏi được xử lý độc lập, chưa hỏi tiếp theo ngữ cảnh hội thoại.
- Khi dùng Gemini, câu hỏi và các đoạn trích liên quan được gửi tới Google. Dùng Ollama thì dữ liệu không rời khỏi máy.
- `Criminal_Law_2015.pdf` là bản 2015 chưa cập nhật các lần sửa đổi sau, chỉ để thử nghiệm, không dùng để tra cứu pháp lý thật.
