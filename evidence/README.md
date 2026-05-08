# Tổng Hợp Evidence Day 22

Project: `2A202600084-HuynhNhutHuy-Day22`

GitHub repository: `https://github.com/TesWy/2A202600084-HuynhNhutHuy-Day22`

LangSmith project: `https://smith.langchain.com/o/cc56b8a4-dc19-4024-84c5-1e3bafca62ab/projects/p/40c9e712-de02-40ee-9b4a-f84fe4204b00`

## Evidence Bắt Buộc

| Hạng mục rubric | File evidence | Trạng thái |
|---|---|---|
| Step 1: LangSmith RAG traces | `01_langsmith_traces.png` | Đã có |
| Step 2: Hai prompt versions trên Prompt Hub | `02_prompt_hub.png` | Đã có |
| Step 2: Log deterministic A/B routing | `02_ab_routing_log.txt` | Đã có |
| Step 3: Ảnh kết quả RAGAS | `03_ragas_scores.png` | Đã có |
| Step 3: Báo cáo RAGAS dạng JSON | `03_ragas_report.json` | Đã có |
| Step 4: Log demo PII validator | `04_pii_demo_log.txt` | Đã có |
| Step 4: Log demo JSON validator | `04_json_demo_log.txt` | Đã có |

Các ảnh phụ được giữ lại để tăng độ rõ ràng khi kiểm tra:

| File phụ | Mục đích |
|---|---|
| `01_langsmith_traces_1.png` | Ảnh gốc LangSmith traces |
| `01_langsmith_traces_2.png` | Ảnh bổ sung LangSmith traces |
| `03_ragas_scores_p1.png` | Ảnh terminal RAGAS phần 1 |
| `03_ragas_scores_p2.png` | Ảnh terminal RAGAS phần 2 |
| `03_ragas_scores_p3.png` | Ảnh terminal RAGAS phần 3 |

## Tóm Tắt RAGAS

Cả hai prompt versions đều được đánh giá trên đủ 50 cặp câu hỏi và đáp án tham chiếu.

| Metric | Prompt V1 | Prompt V2 | Prompt tốt hơn |
|---|---:|---:|---|
| faithfulness | 0.9353 | 0.9433 | V2 |
| answer_relevancy | 0.8737 | 0.4719 | V1 |
| context_recall | 0.7933 | 0.8100 | V2 |
| context_precision | 0.7752 | 0.8009 | V2 |

Best faithfulness: `0.9433`

Target met: `true`

Điều kiện bonus đạt được: cả hai prompt versions đều có faithfulness lớn hơn `0.9`.

## Phân Tích V1 Và V2

Prompt V1 có `answer_relevancy` tốt hơn vì câu trả lời đi thẳng vào câu hỏi hơn và dùng phong cách một đoạn ngắn, dễ khớp với intent của câu hỏi.

Prompt V2 có `faithfulness`, `context_recall`, và `context_precision` tốt hơn vì prompt yêu cầu chọn một finding ngắn, bám sát context được truy hồi. Điểm yếu của V2 là format `Finding` hơi chặt, nên ở một số câu nó trả lời quá hẹp hoặc không khớp đầy đủ với câu hỏi, làm `answer_relevancy` thấp hơn.

Báo cáo cuối cùng được lưu ở cả `data/ragas_report.json` và `evidence/03_ragas_report.json`.

## Tóm Tắt Guardrails

PII validator là custom validator dùng regex. Validator này phát hiện email, số điện thoại, SSN, và số thẻ tín dụng, sau đó thay các phần nhạy cảm bằng placeholder an toàn.

JSON validator cũng là custom validator. Validator này tự sửa các lỗi JSON phổ biến từ LLM như markdown fences, single quotes, và trailing commas. Nếu không sửa được, validator trả về fallback JSON có dạng lỗi có cấu trúc.

## Kiểm Tra An Toàn

File `.env` đã được loại khỏi git bằng `.gitignore`. API keys không được hard-code trong source code.
