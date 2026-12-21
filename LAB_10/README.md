# LAB 10 — Extractive Question Answering (SQuAD v1.1)

**Môn:** Xử lý ngôn ngữ tự nhiên và ứng dụng — Học kỳ I 2026
**Chủ đề:** From Token Classification to Span Prediction
**Dataset:** [SQuAD v1.1](https://huggingface.co/datasets/rajpurkar/squad) — **Model:** `distilbert-base-uncased` + start/end head (fine-tune)

## Cấu trúc thư mục

| File | Nội dung |
|---|---|
| `qa_model.py` | Toàn bộ code lõi: `align_answer` (char span → token span, viết tay theo pseudo-code đề), `prepare_train_features` / `prepare_eval_features` (sliding window), `qa_loss`, vòng train thủ công, `postprocess` (decode span), `exact_match` / `f1_score`, `KeywordOverlapBaseline` |
| `tokenizer_alignment.ipynb` | `input_ids`/`attention_mask`/`token_type_ids`/`offset_mapping`/`overflow_to_sample_mapping`; đối chiếu bài tính tay; các ca biên (answer bắt đầu/kết thúc giữa token, truncation, ngoài window); kiểm tra tự động 20.000 mẫu → `alignment_stats.csv` |
| `qa_finetuning.ipynb` | Baseline, Exp 1 (max_length), Exp 2 (fine-tune + learning curves), Exp 3 (EM vs F1), Exp 4 (lexical overlap), Exp 5 (answer length), thống kê wrong start/end, thí nghiệm distractor / xáo câu, reproducibility |
| `document_qa.py` + `docs/*.txt` + `document_qa_demo.txt` | Mini Document QA (CLI) chạy trên 3 tài liệu mẫu và output của lần chạy demo |
| `calculations.md`, `prediction.md`, `error_analysis.md`, `reflection.md` | Bài tính tay, prediction (viết trước khi chạy; có bảng kiểm chứng ở cuối), phân tích lỗi (28 mẫu), reflection |
| `results.csv` | Baseline + 3 cấu hình `max_length` (EM, F1, thời gian, loss…) |
| `learning_curves.png`, `em_f1_analysis.png`, `answer_length_analysis.png` | Hình sinh từ notebook |
| `error_samples.csv`, `em0_f1pos_examples.csv`, `perturbation_results.csv`, `speed_benchmark.csv`, `alignment_stats.csv` | Dữ liệu phụ sinh từ notebook |
| `artifacts/` | Cache train (`run_len*.json`: lịch sử loss + metric), `test_preds_384.json` (dự đoán test của model chính), `reproducibility.json` |
| `checkpoints/qa_distilbert_384/` | Model chính (≈260 MB, nằm trong `.gitignore`, sinh lại bằng notebook) |

## Cách chạy

```bash
pip install -r requirements.txt   # torch: dùng bản CUDA nếu có GPU (xem comment trong requirements.txt)
jupyter notebook tokenizer_alignment.ipynb     # ~2 phút, chạy được cả trên CPU
jupyter notebook qa_finetuning.ipynb           # cần GPU; xoá artifacts/ + checkpoints/ để train lại từ đầu
python document_qa.py --demo                   # cần checkpoints/qa_distilbert_384 (do notebook tạo)
python document_qa.py --doc docs/hanoi.txt -q "When was Hanoi renamed?"
```

`qa_finetuning.ipynb` có cache: nếu `artifacts/run_len*.json` (và checkpoint 384) đã tồn tại thì không train lại.
Lần chạy cho kết quả dưới đây train 3 cấu hình mất rất lâu do GPU bị chia sẻ (xem mục "Hạn chế").

## Reproducibility (đề mục 30)

| | |
|---|---|
| Model / Tokenizer | `distilbert-base-uncased` (66M param) + `qa_outputs = Linear(768, 2)` / cùng tên, WordPiece lowercase |
| Dataset | SQuAD v1.1 (`rajpurkar/squad`) |
| Train split | 15.000 example lấy từ SQuAD train (≈17% train) |
| Validation split | 2.000 example từ SQuAD train, **tách theo bài viết (title)** khỏi train (10 bài) |
| Test split | SQuAD dev chính thức, 10.570 câu hỏi (tính EM/F1 = max trên các gold) |
| Max sequence length / stride | 128 / 42, 256 / 85, 384 / 128 (model chính 384/128; stride ≈ max_length/3) |
| Batch size / LR / Epochs | 32 / 5e-5 / 2 |
| Optimizer | AdamW (weight decay 0.01), warmup 10% + linear decay, grad clip 1.0, fp16 AMP |
| Decode | top-20 start × top-20 end, `end ≥ start`, độ dài ≤ 30 token, gộp các window theo điểm số `start_logit + end_logit` |
| Seed | 42 (một lần train cho mỗi cấu hình; không lặp seed) |
| Hardware | NVIDIA GeForce RTX 3050 6GB Laptop GPU, torch 2.14.1+cu126, transformers 5.20.2 |
| Training time | xem cảnh báo ở mục "Hạn chế" (128: 1509 s, 256: 7793 s, 384: 807 s — **không so sánh được**) |

## Kết quả

### Experiment 1 + 2 — Context length / fine-tune (test 10.570 câu, 1 seed)

| Model | max_length | stride | EM | F1 | Val loss cuối | Windows train | Train time (s)* |
|---|---|---|---|---|---|---|---|
| Baseline keyword overlap | – | – | 17.46 | 27.92 | – | – | 0 |
| DistilBERT fine-tune | 128 | 42 | 64.92 | 74.90 | 1.016 | 32.021 | 1509 |
| DistilBERT fine-tune | 256 | 85 | 64.53 | 74.29 | 1.333 | 16.558 | 7793 |
| **DistilBERT fine-tune (model chính)** | **384** | **128** | **66.51** | **76.69** | 1.322 | 15.164 | 807 |

\* **Thời gian train không đáng tin** (GPU bị chia sẻ với các job khác trong lúc chạy, và đã gồm cả validation). Benchmark ngắn trong cùng notebook (`speed_benchmark.csv`, 30 step, bs=32) cho 148 / 269 / 388 ms/step ở 128 / 256 / 384, tức ước tính compute 2 epoch ≈ 4.9 / 4.6 / 6.1 phút nếu GPU rảnh. Val loss không so sánh trực tiếp giữa các `max_length` (số window và tỉ lệ window không chứa answer khác nhau).

**Kết luận Exp 1:** tăng context length **không luôn** cải thiện: 128 → 256 giảm nhẹ (−0.4 EM), 256 → 384 tăng +2.0 EM. Chênh lệch tổng chỉ ~1.6 EM với 1 seed nên không đủ chắc chắn. SQuAD có context ngắn (chỉ ~0.8% example cần > 1 window ở 384, 8.6% ở 256, 84% ở 128) và sliding window giữ cho `max_length` nhỏ không mất nhiều. Lý do 384 tốt nhất mình chỉ đoán (ít window hơn nên không phải so sánh điểm số giữa các window), chưa kiểm chứng.

### Tokenization & alignment (`alignment_stats.csv`, 20.000 example train)

| max_length | windows/example | window `outside_window` | `mid_token_start` | `mid_token_end` | Example mất answer |
|---|---|---|---|---|---|
| 128 | 1.84 | 13.949 (38%) | 62 | 98 | 2 / 20.000 |
| 256 | 1.09 | 1.396 | 57 | 92 | 0 |
| 384 | 1.01 | 137 | 57 | 91 | 0 |

Ví dụ của đề (`The capital of France is Paris.`): char span `[25, 30)`, word index 5, token index 14 — khớp bài tính tay. Round-trip (decode lại từ token span) khớp gold ~99.5% ở 384.

### Experiment 3 — EM vs F1 (model 384)

| Model | EM | F1 |
|---|---|---|
| Baseline (keyword overlap) | 17.46 | 27.92 |
| Fine-tuned DistilBERT | 66.51 | 76.69 |

3.540 câu có EM=0; trong đó **2.062 câu có F1>0** (19.5% tổng). 10 ví dụ ở `em0_f1pos_examples.csv`, ví dụ: `21,000` vs `21,000 years` (F1 0.67), `Soviet` vs `Soviet cosmonaut Yuri Gagarin` (0.40), `66|33` vs `33 lb (15 kg)` (0.40), `a steam jet` vs `steam locomotives` (0.50). Biểu đồ: `em_f1_analysis.png`.

### Experiment 4 — Question/Context matching

Overlap = tỉ lệ từ khoá của question có mặt trong câu chứa gold answer.

| Overlap | n | EM | F1 | Baseline EM |
|---|---|---|---|---|
| 0–25% | 1.458 | 53.77 | 62.93 | 4.94 |
| 25–50% | 3.016 | 62.20 | 73.31 | 13.16 |
| 50–75% | 3.235 | 69.58 | 79.47 | 20.06 |
| 75–100% | 2.861 | 74.07 | 84.12 | 25.41 |

Model nhạy với lexical overlap (20 điểm EM giữa nhóm cao/thấp) nhưng ít hơn baseline nhiều. Đây là tương quan (nhóm overlap thấp cũng khác về loại câu hỏi/độ dài), Pearson(overlap, F1) chỉ 0.185. 9 cặp viết tay (ví dụ `What city is the capital of France?` vs `Where do the French ministers have their offices?`) model đúng 9/9 — quá dễ nên không dùng để kết luận.

### Experiment 5 — Answer length (`answer_length_analysis.png`)

| Answer length (từ) | n | EM | F1 | Baseline EM |
|---|---|---|---|---|
| 1 | 3.429 | 72.27 | 78.25 | 29.13 |
| 2–3 | 4.575 | 69.49 | 78.53 | 15.58 |
| 4–6 | 1.648 | 61.29 | 76.34 | 5.70 |
| 7+ | 918 | 39.54 | 62.37 | 4.25 |

Đúng prediction 2: answer dài thì EM giảm mạnh hơn nhiều so với F1 (đến nhóm 4–6).

### Wrong start vs wrong end (toàn test, 3.540 câu EM=0)

| Loại | Số câu |
|---|---|
| chỉ sai end (`wrong_end`) | 652 |
| chỉ sai start (`wrong_start`) | 789 |
| overlap nhưng cả hai sai | 297 |
| `disjoint` (sai hẳn vị trí) | 1.802 |

Tổng số lần start sai = 2.888, end sai = 2.751. Hơn một nửa lỗi là chọn sai vị trí hẳn, không phải lỗi biên; ở lỗi biên, cả hai đầu đều chủ yếu bị kéo dài hơn gold (65–67%). Chi tiết + 28 mẫu phân loại tay: `error_analysis.md`.

### Thí nghiệm kiểm soát: distractor và đổi thứ tự câu (1.500 câu, `perturbation_results.csv`)

| Điều kiện | EM | F1 |
|---|---|---|
| original | 65.93 | 76.22 |
| xáo thứ tự câu | 63.80 | 74.46 |
| +1 / +3 / +6 distractor cùng bài | 65.33 / 64.80 / 63.00 | 75.68 / 75.31 / 73.08 |
| +1 / +3 / +6 distractor bài khác | 65.40 / 63.40 / 62.87 | 75.66 / 74.61 / 73.34 |

Ảnh hưởng nhẹ (≤ ~3 điểm EM). Dự đoán "distractor cùng chủ đề hại hơn" **không** được ủng hộ. Một lần chạy, n=1.500 → chênh lệch nhỏ hơn ~1 điểm không đáng tin.

### Application — Document QA (`document_qa.py`, `document_qa_demo.txt`)

Chạy trên 3 tài liệu (Hanoi, Transformer, chính sách hoàn tiền) × 4–5 câu hỏi. Kết quả thực tế: đúng ở các câu thực tế đơn giản (`1831`, `Red River`, `8.2 million`, `2017`, `30 days`, `The customer`), **sai** ở:
- `Which model is trained with masked language modeling?` → `next sentence prediction. GPT models` (đúng là BERT);
- `How long does a refund take to appear?` → `30 days` (đúng là `5 to 7 business days`);
- `Can I return a digital product?` → `gift cards`;
- câu hỏi không có đáp án: `What is the capital of Japan?` → `Hanoi is the capital of Vietnam` (p=0.37, **không** bị cảnh báo vì ngưỡng 0.3), `Who won the 2022 World Cup?` → `Google` (p=0.002, có cảnh báo).

Model SQuAD 1.1 không có cơ chế no-answer; cảnh báo theo xác suất chỉ là heuristic không đáng tin. Phần mở rộng SQuAD 2.0 (không bắt buộc) **không** được làm.

## Q&A trong đề (mục 28, 33)

**QA vs RAG.** Extractive QA: `Question + Context → Answer span`, context được cung cấp sẵn. RAG: `Question → Retriever → Relevant documents → Context → Generator/QA → Answer`; thêm bước tìm tài liệu (LAB 11) và có thể sinh câu trả lời (LAB 12). LAB 10 giả định context đã có; trong hệ thống thật không thể đưa 10.000 tài liệu vào QA model nên cần retrieval.

**Individual Learning Check** (trả lời ngắn):
1. *Extractive QA khác classification?* Classification cho 1 nhãn mỗi văn bản từ tập nhãn cố định; QA chọn một span trong input, "không gian đầu ra" phụ thuộc vào độ dài context.
2. *Vì sao cần start và end?* Answer là một đoạn `[i, j]` có độ dài thay đổi; cần hai đại lượng, mỗi cái là phân phối softmax trên các vị trí token.
3. *Character offset khác token index?* Character offset đếm ký tự trong chuỗi gốc (SQuAD cho `answer_start`); token index đếm sub-word token trong input (`[CLS] q [SEP] c [SEP]`), nên cùng `Paris` có char 25, word 5, token 14.
4. *Vì sao cần offset mapping?* Để đổi char span (nhãn của dataset) sang token span (nhãn của model) và ngược lại khi decode ra text, đặc biệt vì sub-word và special token làm lệch chỉ số.
5. *stride?* Số token overlap giữa hai window liên tiếp khi cắt context dài, để answer không bị cắt đôi ở biên window.
6. *Vì sao chia nhiều window?* Context vượt `max_length` thì không đưa hết vào model; truncation thuần túy có thể vứt mất answer (xem `alignment_stats.csv`: ở 128 tới 38% window không chứa answer nhưng chỉ 2/20.000 example mất hẳn answer nhờ sliding window).
7. *EM đo gì?* Tỉ lệ dự đoán khớp **hoàn toàn** gold sau normalization (lowercase, bỏ dấu câu, bỏ `a/an/the`) — rất nghiêm ngặt.
8. *F1 của QA khác accuracy?* Tính trên tập từ (precision/recall giữa token của prediction và gold) cho từng câu rồi trung bình, nên cho điểm một phần; accuracy là đúng/sai.
9. *Vì sao F1>0 mà EM=0?* Span chồng một phần lên gold (thêm/thiếu từ, lệch biên); ví dụ `France` vs `Paris France` → F1 = 0.667. Trong lab: 19.5% test.
10. *Wrong-start vs wrong-end?* Sai điểm bắt đầu span (end đúng) vs sai điểm kết thúc (start đúng); đo riêng vì hai head độc lập (789 vs 652 câu chỉ sai một đầu ở lab này).
11. *Extractive QA khác RAG?* Xem trên.
12. *Khi nào extractive QA không trả lời được?* Khi đáp án không có trong context (SQuAD 2.0 / no-answer), khi cần suy luận/tổng hợp nhiều đoạn hoặc tính toán, hoặc khi đáp án không phải một span liền mạch.

## Hạn chế cần biết khi đọc kết quả

- **Chỉ train 15.000 example × 2 epoch, 1 seed, mỗi cấu hình 1 lần.** EM/F1 thấp hơn DistilBERT train đầy đủ (~77 EM / 85 F1) và chênh lệch giữa các `max_length` (≤ 2 điểm) nằm trong mức nhiễu của một seed; **không** kết luận được `max_length` nào tốt hơn một cách chắc chắn.
- **Thời gian train không đáng tin** (GPU chia sẻ với các job lab khác, có lúc bị chậm hàng chục lần; 256 mất 7793 s, 384 mất 807 s). `speed_benchmark.csv` cũng đo trên GPU chung nên chỉ mang tính tham khảo.
- **Val loss của `max_length` 128/256 tính ở fp32, của 384 ở fp16 autocast** (đổi code giữa các lần chạy để tăng tốc); khác biệt số học nhỏ nhưng không bằng 0. Val set chỉ 10 bài viết nên val EM/F1 (≈57.5) thấp hơn test và nhiễu theo chủ đề.
- Baseline là heuristic đơn giản theo đề (80% lần chọn đúng câu chứa answer, nhưng chọn span trong câu rất yếu).
- Exp 4: nhóm overlap bị nhiễu bởi loại câu hỏi/độ dài; 9 cặp thủ công quá dễ. Câu hỏi kiểu "wording ≠ answer wording" khó hơn thực sự cần tập dữ liệu paraphrase riêng.
- Thí nghiệm distractor chèn câu ngẫu nhiên (có thể cắt mạch văn), n=1.500, một lần chạy.
- Phân tích lỗi: 28 mẫu đọc tay, giải thích nguyên nhân là **giả thuyết** chưa kiểm chứng; classification biên so với gold gần nhất (SQuAD dev có nhiều gold khác biên).
- `document_qa.py`: model luôn trả về một span; ngưỡng confidence 0.3 là tuỳ ý, không phải bộ phát hiện no-answer.
- Không làm phần mở rộng SQuAD 2.0 (đề ghi không bắt buộc).

## AI policy

Mục 29 của đề **không cho phép** giao AI làm thay: character/token alignment, tính start/end, prediction, tính metric, error analysis, reflection. **Trong lab này toàn bộ các phần đó (kể cả `calculations.md`, `prediction.md`, `error_analysis.md`, `reflection.md`, `align_answer`, EM/F1, các nhận xét "kiểm chứng") do Claude Code (Claude Sonnet 5.5) viết theo yêu cầu**, nên sinh viên cần tự đọc, tính lại, sửa theo cách hiểu của mình và ghi rõ phần đã sửa trước khi nộp.

**AI assistance statement**
- **Tool:** Claude Code (Claude Sonnet 5.5)
- **What was generated:** toàn bộ code (`qa_model.py`, `document_qa.py`, hai notebook), tài liệu mẫu trong `docs/`, các file `.md`, README
- **What was modified:** _(sinh viên điền)_
- **What was verified:** loss thủ công (`qa_loss`) trùng loss tích hợp của HuggingFace (sai lệch < 1e-5); `align_answer` khớp bài tính tay (char 25..30 → token 14..14) và round-trip ~99.5% trên 3.000 example; F1 tay khớp hàm `f1_score` (0.667 / 0.8 / 0.5); notebook chạy hết không lỗi; _(sinh viên bổ sung phần đã tự kiểm tra)_. Prediction được ghi trước khi chạy experiment (bảng kiểm chứng ở cuối `prediction.md`).
