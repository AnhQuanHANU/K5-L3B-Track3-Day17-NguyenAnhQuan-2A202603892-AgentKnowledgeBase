# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Nguyễn Anh Quân · **MSSV:** 2A202603892 · **Provider / model:** `LLM_PROVIDER=openai` (`OPENAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/`), benchmark chạy trên `MODEL_STRONG=gemini-3.1-flash-lite`, `MODEL_FAST=gemini-3.5-flash-lite` (đơn giá khai báo \$0.25 / \$1.50 cho 1M token in/out).

## 0. Đọc repo (mục 0.1)

1. **Tính công bằng của benchmark & gom token đa luồng:** Tất cả 6 hệ thống trong [`kb/benchmark.py`](kb/benchmark.py) gọi chung `flat_rag.generate()` và `llm.chat(..., tier="strong")` (cùng `ANSWER_SYSTEM`, cùng `MODEL_STRONG`, cùng `max_tokens`), chỉ khác phần **context** đưa vào generator. Trong [`kb/llm.py`](kb/llm.py), mỗi thread giữ một bộ đếm `Usage` riêng trong `threading.local()` (`_local`); hàm `imap()` gọi `reset_usage()` đầu mỗi worker và dùng `_merge(parent, child)` (dưới `_lock`) để cộng dồn `calls`, `input_tokens`, `output_tokens`, `seconds` về thread cha.
2. **Metadata của `data/raw/*.md`:** Mỗi trang có frontmatter gồm `url`, `title`, `section`, `prev`, `next`, `links`, `symbols`. Trong đó `prev`/`next` và `links` dùng làm cạnh điều hướng `NEXT` / `LINKS_TO` ở Part 5 và `tool_follow_links` ở Part 3; `symbols` dùng tạo cạnh tất định `MENTIONS` (`Page -> Symbol`) và `MEMBER_OF` (`Symbol -> Object`) ở Part 5.
3. **Phân loại câu hỏi trong `data/questions.json` (`n=25`):** `single_hop` (13), `multi_hop` (4), `cross_component` (3), `aggregation` (2), `unanswerable` (2), `conflict` (1). Dự đoán ban đầu: `flat` RAG sẽ gặp khó ở nhóm `conflict` (`q11`), `aggregation` (`q07`, `q21`), và `multi_hop` nhiều trang; thực tế mục 7 cho thấy `flat` thua đúng ở `conflict` (`50%`) và `aggregation` (`q07=0.5`), nhưng đạt `100%` ở `multi_hop`.

## 1. Khám phá corpus

Tổng **110 trang** tài liệu (`443,612` ký tự, trung bình `4,033` ký tự/trang).

| Section | Số trang | Section | Số trang |
|---|---|---|---|
| `timeline-js` | 24 | `best-practices` | 7 |
| `timeline-react` | 21 | `integrations` | 6 |
| `examples` | 13 | `about` | 5 |
| `features` | 12 | `graph-nexus` | 3 |
| `installing` | 10 | `site` | 1 |
| `basics` | 8 | **Tổng** | **110** |

- **Trang dài nhất / ngắn nhất:** `graph-nexus-timeline-js-api` (`41,246` ký tự) / `examples-teammessages` (`105` ký tự).
- **Số cặp gần trùng:** `16` cặp cross-section (chủ yếu `graph-nexus-timeline-react-*` trùng `graph-nexus-timeline-js-*`, Jaccard 5-shingle `>= 0.5`).
- **Top symbol / trang được link nhiều nhất:** `Chart.load` (12 trang), `Chart.layout` (10), `Chart.foreground` (8); trang trung tâm `graph-nexus-api` được 37 trang trỏ tới.
- **Nhận xét:** Tài liệu có tới 45 trang `timeline-js`/`timeline-react` gần như song trùng, nên top-k chunk rất dễ bị tràn bởi 2 phiên bản của cùng nội dung; các trang API rất dài (41K ký tự) nếu cắt cửa sổ cố định sẽ làm mất ngữ cảnh đầu mục, đồng thời thông tin về một tính năng (như PDF export) nằm rải ở nhiều trang và có chỗ mâu thuẫn nhau.

## 2. Chunking, BM25, flat RAG

Thống kê: `fixed_chunks` tạo **499** chunk (TB `1,041` ký tự), `heading_chunks` tạo **808** chunk (TB `567` ký tự, gọn hơn ~45%). Thử nghiệm so sánh trên 6 câu:

| Câu hỏi | Gold page(s) | `fixed` top-6 có gold? | `heading` top-6 có gold? | Context tokens (`fixed` → `heading`) |
|---|---|---|---|---|
| `q01` (WebGL check) | `graph-nexus-integrations-webgl` | Có (`1.0`) | Có (`1.0`) | `1555 → 451` |
| `q03` (default layout) | `graph-nexus-basics-layout-basics` | Có (`1.0`) | Có (`1.0`) | `1755 → 910` |
| `q04` (combo arrangement) | `basics-combos`, `basics-layout-basics` | Có (`1.0`) | Có (`1.0`) | `1810 → 1283` |
| `q06` (self links + PageRank) | `features-self-links`, `graph-centrality` | Có (`1.0`) | Có (`1.0`) | `1808 → 1042` |
| `q11` (PDF third-party lib) | `pdf-export`, `about-security`, `third-party-libraries` | Thiếu `pdf-export` (`0.67`) | Đủ cả 3 (`1.0`) | `1850 → 876` |
| `q16` (serialize aggregate links) | `graph-nexus-features-aggregate-links` | Có (`1.0`) | Có (`1.0`) | `1620 → 879` |

- **Vì sao breadcrumb + tách `camelCase` giúp BM25:** Nhiều mục con có nội dung ngắn (ví dụ `None. The PDF writer is built into Nexus...` ở `q11`); nếu cắt cố định hoặc bỏ tiêu đề, chunk mất tên chủ thể nên BM25 không bắt được `PDF Export` hay `Dependencies`. Breadcrumb `"Page > H2 > H3"` gắn ngữ cảnh vào từng chunk, còn tokenizer tách `GraphNexus.webGLSupport()` thành `graphnexus`, `webglsupport`, `web`, `gl`, `support` giúp truy vấn tự nhiên lẫn tên hàm chính xác đều khớp.

## 3. Agentic loop

| Câu | Số bước (`steps`) | Chuỗi hành động (`trace`) | Dừng vì |
|---|---|---|---|
| `q01` (`single_hop`) | `1` | `answer` | Đủ chứng cứ ngay sau `tool_search` ban đầu (`sufficient=True`) |
| `q07` (`aggregation`) | `2` | `open_page('graph-nexus-features-graph-centrality')` (added 1) → `answer` | Đủ chứng cứ sau khi mở toàn trang centrality (`score: 0.5 → 1.0`) |
| `q23` (`multi_hop`) | `2` | `open_page('graph-nexus-basics-combos')` (added 1) → `answer` | Đủ chứng cứ về `lens` arrangement cho circular combo |
| `q24` (`unanswerable`) | `2` | `search('commercial license cost price')` (+2) → `search('pricing commercial license cost')` (+0) | Bị kẹt (`added=0`), `sufficient=False` → từ chối trả lời (`score=1.0`) |

- **Chi phí tăng thêm:** Trung bình `agentic` dùng **2.1 LLM calls/câu** (`1,927 / 102` tokens, `9.21s`, `\$0.0006/q`) so với `flat` là **1.0 call/câu** (`1,057 / 71` tokens, `3.77s`, `\$0.0004/q`) — tức tốn gấp `~2.1×` số lần gọi và `~1.7×` chi phí thực tế (`\$0.00063` vs `\$0.00037`).

## 4. Compiled wiki

- **Dòng `CONFLICT:` trong `data/wiki/_lint.md`:**
  > `- **export**: CONFLICT: PDF export requires no dependencies as stated in multiple sources [examples-paymentsinvestigation][graph-nexus-features-pdf-export][graph-nexus-timeline-js-export][graph-nexus-timeline-react-export][examples-projecttimeline][graph-nexus] vs PDF export requires PDFKit and optionally SVG-to-PDFKit as third-party plugins [graph-nexus-about-security][graph-nexus-integrations-third-party-libraries].`
  - **Kiểm tra trên trang gốc:** Xác nhận đúng 100%. Trang `data/raw/graph-nexus-features-pdf-export.md` ghi `"## Dependencies\nNone. The PDF writer is built into Nexus..."`, trong khi `data/raw/graph-nexus-about-security.md` và `third-party-libraries.md` lại ghi *"Using PDF chart export requires importing PDFKit and optionally SVG-to-PDFKit"*. Ngoài ra `export` và `time` đều bắt được conflict thật; tuy nhiên 3/7 dòng ở `_lint.md` bị nhiễu false positive do bộ lọc kiểm tra chuỗi `"CONFLICT"` bắt nhầm cụm `"no conflict"` / `"prevent conflicts"`.
- **Chi phí index wiki (`out/index_costs.json`):** `132` lời gọi (`110` enrich + `22` compile topic), `189,004` token vào / `44,509` token ra, thời gian LLM `558.2s`, chi phí **\$0.0797** (được ghi khi chạy với OpenRouter `gpt-4.1-mini` / `nano`).

## 5. Knowledge graph

Tổng **948 node**, **3,536 cạnh** (so với chỉ lớp tất định + suy diễn không LLM: **398 node**, **1,398 cạnh**).

| Loại node | Số lượng | Quan hệ (`relation`) | Số lượng | Lớp |
|---|---|---|---|---|
| `Symbol` / `Object` | `266` / `11` | `MENTIONS` / `MEMBER_OF` | `434` / `256` | `deterministic` |
| `Page` / `Section` | `110` / `11` | `LINKS_TO` / `IN_SECTION` / `NEXT` | `347` / `110` / `95` | `deterministic` |
| `Feature` / `Option` / `Value` | `139` / `135` / `87` | `CONFIGURED_BY` / `PART_OF` / `REQUIRES` | `224` / `178` / `156` | `llm` |
| `Library` / `Method` / `Event` / `Mode` / `Component` | `59` / `50` / `25` / `25` / `30` | `DEFAULT_IS` / `IGNORES` / `ALTERNATIVE_TO` / `INCOMPATIBLE_WITH` / `REPLACED_BY` | `74` / `32` / `30` / `23` / `11` | `llm` |
| *(suy diễn)* | — | `MENTIONED_IN` / `RELATED` | `996` / `570` | `derived` |

- **Tỉ lệ triple bị loại (kiểm tra trên 730 triple thô từ cache LLM):** sai ontology / rỗng `0.0%` (`0/730`), sai `evidence_ok()` `0.3%` (`2/730`), còn lại `728` triple hợp lệ (lưu ý `45` trang cuối hoàn tất trên Gemini tốn `\$0.0367` trong `index_costs.json`; ước tính cả 110 trang `~ \$0.09`).
- **3 triple hữu ích nhất:**
  1. `3D view -[INCOMPATIBLE_WITH]-> map mode` (`[graph-nexus-features-3d-view]` — trả lời trực tiếp câu hỏi xung đột tính năng)
  2. `revealHeatmapAlpha -[INCOMPATIBLE_WITH]-> event folds` (`[graph-nexus-timeline-react-heatmap]`)
  3. `bind() events -[REPLACED_BY]-> on() events` (`[graph-nexus-basics-events-basics]`)
- **1 triple sai lọt qua bộ lọc:** `Established features -[REPLACED_BY]-> Beta` (`[graph-nexus-about-alpha-beta-features]`, evidence: *"Once we've made further improvements to Beta features ... they move out of..."*). Lọt vì câu trích xuất đúng có thật trên trang (`evidence_ok=True`) và quan hệ `REPLACED_BY` hợp lệ ontology, nhưng LLM đảo ngược chiều `head <-> tail` (đáng ra `Beta` trưởng thành thành `Established`, không phải ngược lại).

## 6. GraphRAG

- **`q11` (*"Does PDF export in Nexus require any third-party library?"*):** Seeds gồm `['ent:pdf export', 'ent:export', 'ent:nexus', 'page:graph-nexus-integrations-third-party-libraries', 'page:graph-nexus-about-security', 'page:graph-nexus-basics-architecture']`. Subgraph đạt **197 node, 499 cạnh**; top-6 trang giữ lại trong context gồm đủ cả 3 gold page (`about-security`, `features-pdf-export`, `third-party-libraries`) cùng `basics-architecture`, `graph-nexus`, `timeline-react-export` (recall `1.0`, ngang bằng `flat` heading top-6 nhưng `graph` lấy trực tiếp cạnh `REQUIRES`/`IGNORES` cùng trích dẫn gốc).
- **Bỏ hub cut-off (`HUB_DEGREE=40`):** Trên `q11`, nếu bỏ ngưỡng cắt hub (ví dụ `api-signatures` bậc `217`, `api` bậc `135`), subgraph phình từ **197 → 340 node** và **499 → 915 cạnh** (+83% nhiễu cấu trúc). Trên câu 3D/map mode, số node tăng từ **355 → 649** (`1,814` cạnh — gần như kéo cả đồ thị vào context), làm loãng ranking của cạnh ngữ nghĩa quan trọng.

## 7. Benchmark

Bảng chính từ [`out/benchmark.md`](out/benchmark.md) (25 câu, `MODEL_STRONG=gemini-3.1-flash-lite`, `0` lỗi):

| system | accuracy | 95% Bootstrap CI (1000 resamples) | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|---|
| `closed_book` | 44% | `[30%, 58%]` | 0% | 3.76 | 1.0 | 41 / 104 | 0.0002 | 0 |
| `flat` | 94% | `[86%, 100%]` | 93% | 3.77 | 1.0 | 1057 / 71 | 0.0004 | 0 |
| `agentic` | **96%** | `[90%, 100%]` | 92% | 9.21 | 2.1 | 1927 / 102 | 0.0006 | 0 |
| `wiki` | 60% | `[42%, 78%]` | 96% | 3.10 | 1.0 | 1776 / 42 | 0.0005 | 0 |
| `graph` | 84% | `[70%, 96%]` | 77% | 3.46 | 1.0 | 2751 / 50 | 0.0008 | 0 |
| `hybrid` | 94% | `[88%, 100%]` | **98%** | 3.42 | 1.0 | 2969 / 65 | 0.0008 | 0 |

1. **Hệ thống thắng theo loại câu:** `agentic` dẫn đầu tổng thể (**96%**) và đạt **100%** ở `aggregation` (`n=2`), nhờ bước `open_page` ở `q07` lấy đủ bảng mọi thước đo centrality trong khi `flat`/`graph`/`hybrid` đều thiếu (`0.5`). `wiki` thắng tuyệt đối ở `conflict` (`q11`: **100%** vs `50%` của mọi hệ khác) nhờ bước biên dịch tổng hợp đối chiếu trước hai phía `PDFKit` vs `"None"`. `closed_book` thua nặng nhất (`44%`), thậm chí bịa lệnh `npm install @nexus-graph/sdk` cho câu không tồn tại `q25` (`0.0`).
2. **Recall có giải thích accuracy không?** Có xu hướng tương quan nhưng **không đủ**. Ví dụ `wiki` đạt recall **96%** nhưng accuracy chỉ **60%**: ở `q01`, `q04`, `q08`, `q13`, wiki trích nguồn đúng trang gốc nên regex `cited` ghi nhận recall `1.0`, nhưng quá trình tóm tắt `<=10 facts/trang` đã làm rơi tên hàm chính xác (`GraphNexus.webGLSupport()`) hoặc chi tiết nhỏ nên generator đành trả lời `"The documentation does not cover this"` (`score=0.0`). Ngược lại ở `q11`, `flat`/`hybrid` đạt recall `1.0` nhưng chỉ ghi `0.5` vì generator chọn theo đa số nguồn nói cần PDFKit thay vì cảnh báo mâu thuẫn.
3. **Điểm hòa vốn của `wiki` / `graph`:** Trên cấu hình hiện tại (`\$0.25 / \$1.50`), `flat` tốn `\$0.00037/q` thực tế đã **rẻ hơn** cả `wiki` (`\$0.00051/q`, do context wiki TB `1,832` tok > `962` tok của `heading_chunks`) và `graph` (`\$0.00076/q`, `2,497` tok), nên **không có điểm hòa vốn tiền token** so với `flat` ở tập 110 trang này. Nếu so `wiki` với `agentic` (`\$0.00063/q`, chênh tiết kiệm `\$0.00012/q`), điểm hòa vốn cho phí index wiki (`\$0.0797`) là khoảng `~664` truy vấn (`0.0797 / 0.00012`). Với `graph`, chi phí mỗi query cao hơn `flat` và `agentic` nên giá trị nằm ở độ tin cậy cấu trúc và giải trình nguồn chứ không phải tiết kiệm token.
4. **Kiểm tra tay 5 phán quyết của judge:** Đồng ý **4.5–5/5**:
   - `wiki q11` (`1.0`): Nêu đủ cả hai phía mâu thuẫn và trích slug — hoàn toàn chuẩn.
   - `flat q11` (`0.5`): Chỉ nêu PDFKit, bỏ qua trang nói built-in — chấm `0.5` đúng rubric.
   - `wiki q01` (`0.0`): Wiki trả lời không tìm thấy dù gold cần `GraphNexus.webGLSupport()` — chuẩn `0.0`.
   - `closed_book q25` (`0.0`): Bịa gói `@nexus-graph/sdk` cho Svelte — chuẩn `0.0`.
   - `agentic q12` (`0.5`): Đúng cả font `Helvetica` lẫn ký tự `?`, chỉ thiếu gợi ý xuất SVG nên bị trừ nửa điểm (`0.5`) — đúng nhưng hơi chặt.
   - *Thiên lệch cần lưu ý:* Dùng cùng model (`gemini-3.1-flash-lite`) làm cả generator lẫn judge có nguy cơ tự ưu tiên văn phong ngắn gọn của chính mình (self-preference bias), tuy nhiên ở bài này judge bám khá sát danh sách gạch đầu dòng trong `expected`.
- **Giới hạn kết quả:** Cỡ mẫu nhỏ (`n=25`, đặc biệt `conflict` chỉ có `1` câu, `aggregation` có `2` câu nên CI 95% của các hệ thống đầu bảng giao nhau rộng `[86%, 100%]` vs `[90%, 100%]`); mỗi hệ chạy `1` lần; chi phí benchmark dùng đơn giá công bố Google AI Studio cho `gemini-3.1-flash-lite` (`\$0.25/\$1.50`), còn `wiki` index giữ nguyên số liệu chạy trước đó trên OpenRouter (`gpt-4.1-mini`/`nano`).

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn kiến trúc **Heading-chunk Flat RAG kết hợp Agentic fallback** (cộng thêm một job compile wiki định kỳ chỉ để chạy `_lint.md`), vì `heading_chunks` + BM25 đã đạt **94% accuracy** chỉ với **1 LLM call** và **\$0.00037/câu** — rẻ bằng một nửa `graph`/`hybrid` và không tốn chi phí duy trì đồ thị khi docs thay đổi. Chỉ kích hoạt vòng lặp `agentic` (giúp nâng lên **96%**, đặc biệt ở câu `aggregation` như `q07` và câu ngoài phạm vi `q24–q25`) khi điểm truy xuất ban đầu thấp hoặc câu hỏi đa ý, đồng thời giữ pipeline `compile_wiki` chạy hàng tuần trong CI để bắt sớm các mâu thuẫn tài liệu như lỗi `PDFKit` ở `q11`."*
