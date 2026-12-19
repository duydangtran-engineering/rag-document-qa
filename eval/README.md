# Bộ đánh giá RAG

Chạy từ thư mục gốc `RAG_PBL5` (đã activate `.venv`).

| Script | Gọi LLM? | Làm gì |
|---|---|---|
| `python eval/check_set.py` | Không, không cần GPU | Kiểm tra `eval_set.json` khớp tài liệu **đã nạp**: gold có thật trong chunk không, có mơ hồ không, nguồn có tồn tại không |
| `python eval/eval_retrieval.py --show-fail` | Không | Hit@1/3/K, MRR, **gold có nằm trong ngữ cảnh gửi LLM không**, ngưỡng từ chối, thời gian. `--no-rerank`, `--no-hybrid`, `--k 8` để thử nhanh |
| `python eval/run_compare.py` | Không | 6 cấu hình (RAG cơ bản → hệ thống hiện tại; bge-m3 so với e5; có/không reranker) → `results/compare_<ngày>.md` |
| `python eval/eval_answers.py --provider gemini\|ollama` | Có (1 lượt/câu) | Câu trả lời có đủ ý, có trích dẫn hợp lệ, có từ chối đúng không. Cache theo từng model nên chạy rải nhiều ngày và đổi model xen kẽ được |
| `python eval/eval_answers.py --compare` | Không | Bảng đối chiếu mọi model đã chạy |
| `python eval/check_ingestion.py` | Không | Kiểm tra nhanh nhận diện tiêu đề/mục khi sửa loader |

## Quy trình khuyên dùng

1. Bỏ tài liệu vào `data/documents/`, `python ingest.py --reset`.
2. `python eval/check_set.py` — sửa mọi dòng `THIẾU` (gold gõ sai / bị cắt ngang ranh giới chunk). Dòng `MƠ HỒ` chỉ là cảnh báo.
3. **Tự đối chiếu từng gold với PDF gốc.** Bộ câu hỏi do Claude soạn từ nội dung đã đọc ra; script chỉ chứng minh cụm chữ có trong chunk, không chứng minh đáp án đúng.
4. `python eval/run_compare.py` (mất 15–30 phút trên RTX 3060, phần lớn là nạp lại tài liệu cho 3 kho thử nghiệm; lần sau dùng lại kho). Có thể chạy một phần: `--only b0_coban,b3_hientai`; dựng lại bảng từ kết quả có sẵn: `--report-only`.
5. So sánh Gemini và Ollama: chạy `eval_answers.py` cho từng model rồi `--compare`. Mở `results/answers_review_<model>.csv` bằng Excel, chấm tay cột `CHAM_TAY` (đúng / thiếu / sai / bịa). **Số chấm tay mới là số đưa vào báo cáo**, chấm tự động chỉ là từ khoá.

## Bộ câu hỏi (`eval_set.json`)

Soạn lại ngày 06/11/2026 cho bộ tài liệu hiện tại: `baocao_chinhsach_bhxh.pdf` (báo cáo chính sách BHXH), `Criminal_Law_2015.pdf` (Bộ luật Hình sự 2015, bản in từ web), `DoanhNghiepVN_2019.pdf` (Sách trắng doanh nghiệp Việt Nam 2019, nhiều bảng số liệu). Mỗi câu có `gold` (cụm chữ chép nguyên văn từ PDF — mỗi nhóm là các cách viết thay thế, mọi nhóm phải xuất hiện) và `answer_keywords` (chấm câu trả lời). Loại câu: fact, paraphrase, casual (văn nói, không dấu câu), article, list, cross_chunk, multi, abbreviation, table, oos (ngoài tài liệu — hệ thống phải từ chối), summary.

Gold dài 20–60 ký tự và nằm gọn trong một dòng/đoạn để không bị cắt ngang ranh giới chunk. Khi thêm tài liệu mới, thêm câu hỏi cho nó và chạy lại `check_set.py`.

Kết quả của giai đoạn 1 (bộ tài liệu cũ, 43 câu, Hit@5 41/43, MRR 0,752) nằm ở `results/giai_doan_1/` — không so trực tiếp với bộ mới vì tài liệu và câu hỏi đã đổi.

## Diễn giải

- Bộ câu hỏi nhỏ: chênh 1–2 câu là nhiễu.
- Cấu hình B0 đọc PDF thô nên cụm gold chép từ bản làm sạch có thể không khớp vì nhiễu chèn giữa câu; đó là một phần cái giá thật của việc không làm sạch, nhưng phải nói rõ khi trình bày.
- Ngưỡng `RERANK_MIN_SCORE` chỉnh cho bge-reranker; không dùng lại cho reranker khác mà chưa đo.
