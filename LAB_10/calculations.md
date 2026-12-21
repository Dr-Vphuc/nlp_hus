# Calculations — LAB 10

> Tính tay trước, sau đó đối chiếu với code (`tokenizer_alignment.ipynb`, mục "Đối chiếu bài tính tay").
> Quy ước: chỉ số bắt đầu từ 0; `end` của token span là **inclusive** (token cuối của answer), `end` của character span là **exclusive** (như `offset_mapping`).

## Bài 1 — Start / End

Context đã tokenize (theo từ): `[The, capital, of, France, is, Paris, .]`
Index:                           `  0     1      2    3      4    5    6`

Question: `What is the capital of France?` — Answer: `Paris`

- `Paris` là token số 5, nên `start = 5`, `end = 5` (answer chỉ gồm 1 token → start = end).
- Answer = `C[start..end] = C[5..5] = "Paris"`. Điều kiện: `start ≤ end`.

Thay bằng context `The capital of France is Paris.` với answer `capital of France`:

- `capital` là token 1, `France` là token 3 → `start = 1`, `end = 3`.
- Answer = `C[1..3] = [capital, of, France]` = `"capital of France"`. Độ dài span = `end − start + 1 = 3` token.
- Lưu ý: ví dụ này chỉ để tập tính start/end. Nó **không phải** câu trả lời đúng của câu hỏi `What is the capital of France?` (câu trả lời đúng vẫn là `Paris`), vì vậy một QA model thật sự sẽ không dự đoán span này.

## Bài 2 — Start Loss

Gold start = token 5. Phân phối start của model:

| Position | 0 | 1 | 2 | 3 | 4 | 5 | 6 | Tổng |
|---|---|---|---|---|---|---|---|---|
| P(start) | 0.02 | 0.05 | 0.03 | 0.10 | 0.15 | **0.60** | 0.05 | 1.00 ✔ |

- `L_start = −log P_start(5) = −ln(0.60) = 0.5108`
- Tham chiếu: nếu model đoán đều (uniform, 7 vị trí) thì `L = −ln(1/7) = ln 7 = 1.9459`. Model có `0.5108 < 1.9459` nghĩa là đã tốt hơn đoán ngẫu nhiên.
- Nếu model chắc chắn tuyệt đối (P = 1) thì L = 0; nếu chỉ P = 0.05 (vị trí 1 hoặc 6) thì `L = −ln 0.05 = 2.9957`.

Đề bài không cho bảng end probability ("tương tự với end probability"), nên **giả định** (để tính ví dụ): `P_end(5) = 0.50`.

- `L_end = −ln(0.50) = 0.6931`
- `L = (L_start + L_end) / 2 = (0.5108 + 0.6931) / 2 = 0.6020`

**Vì sao cần hai prediction (start và end) thay vì một?**
Answer là một **span** `[start, end]`, tức là hai đại lượng: vị trí bắt đầu và vị trí kết thúc (và do đó độ dài span thay đổi theo từng câu hỏi). Một prediction duy nhất chỉ xác định được một điểm; không thể biểu diễn được span có độ dài tuỳ ý (1 token như `Paris`, 3 token như `capital of France`, hay 10+ token). Hai head độc lập `start_classifier`, `end_classifier` (mỗi head = một vector `w ∈ ℝ^d`, logit tại token `t` là `wᵀh_t`) chỉ cần `2·T` điểm số thay vì `T²/2` điểm số nếu muốn chấm cho toàn bộ cặp `(i,j)`; khi decode mới ghép `(i,j)` thoả `i ≤ j`, `j − i + 1 ≤ max_answer_len` và chọn cặp có `start_logit_i + end_logit_j` lớn nhất. Hai loss riêng cũng cho tín hiệu học tách biệt (model có thể đúng start nhưng sai end — xem error analysis).

## Bài 3 — Character Span

Context: `The capital of France is Paris.`

Đánh index từng ký tự:

```
T h e _ c a p i t a l _ o f _ F r a n c e _ i s _ P a r i s .
0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30
```

1. Ký tự đầu của `Paris` (chữ `P`): index **25**.
2. Ký tự cuối (chữ `s`): index **29** (còn `.` ở index 30).
3. Answer span theo character: `[25, 30)` (start = 25, end exclusive = 30), tương đương inclusive `25..29`. Độ dài = 30 − 25 = 5 = `len("Paris")` ✔. `answer_start = 25`.
4. Sau tokenization với input `[CLS] what is the capital of france ? [SEP] the capital of france is paris . [SEP]` (DistilBERT uncased):

   | idx | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | **14** | 15 | 16 |
   |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
   | token | [CLS] | what | is | the | capital | of | france | ? | [SEP] | the | capital | of | france | is | **paris** | . | [SEP] |
   | offset (context) | | | | | | | | | | (0,3) | (4,11) | (12,14) | (15,21) | (22,24) | **(25,30)** | (30,31) | |

   Token `paris` có offset (25, 30) khớp chính xác với character span [25, 30).
5. `start_token = 14` (vì `25 ≤ 25 < 30`).
6. `end_token = 14` (vì `25 < 30 ≤ 30`).

**Phân biệt ba loại index (cùng một câu trả lời `Paris`):**

| Loại index | Giá trị | Đếm trên cái gì |
|---|---|---|
| character index | 25 (start), 30 (end, exclusive) | ký tự trong `context` |
| word index | 5 | từ khi tách theo khoảng trắng *trong context* |
| token index | 14 | token trong **input đầy đủ** `[CLS] question [SEP] context [SEP]` (question chiếm 9 vị trí đầu) |

Nếu nhầm token index với word index (5) thì sẽ trỏ vào `of` (token 5 của input là `of` của question) — sai hoàn toàn. Đây là lý do bắt buộc phải qua `offset_mapping`, và chỉ tìm trong các token có `sequence_id == 1` (token của context).

## Bài 4 — F1 token-level

Gold = `Paris France` (token: `{paris, france}`), Prediction = `France` (token: `{france}`).

- Số token chung = 1 (`france`)
- Precision = 1 / |pred| = 1 / 1 = **1.0**
- Recall = 1 / |gold| = 1 / 2 = **0.5**
- F1 = 2·P·R / (P + R) = 2·1·0.5 / 1.5 = 1 / 1.5 = **0.6667**
- EM = 0 (vì `"france" ≠ "paris france"`), nhưng F1 = 0.667 > 0.

Ví dụ thứ hai: Gold = `New York City`, Prediction = `New York` → chung 2 token: P = 2/2 = 1, R = 2/3, F1 = 2·1·(2/3) / (1 + 2/3) = (4/3)/(5/3) = **0.8**; EM = 0.
Ví dụ thứ ba (có lẫn từ thừa): Gold = `Paris`, Prediction = `the city of Paris` → sau normalize (bỏ mạo từ `the`) còn `city of paris` (3 token): P = 1/3, R = 1/1 = 1, F1 = 2·(1/3)·1 / (4/3) = **0.5**; EM = 0.

> Lưu ý "token" trong F1 của SQuAD là **từ** sau normalize (lowercase, bỏ dấu câu, bỏ `a/an/the`, tách theo khoảng trắng), không phải sub-word token của tokenizer.

## Bài 5 — Wrong start / wrong end (đếm tay)

Gold `New York City` ở character span `[s, e)`:
- Prediction `New York`: start đúng, end sai (`wrong_end`) — end token trỏ vào `York` thay vì `City`.
- Prediction `York City`: start sai, end đúng (`wrong_start`).
- Prediction `in New York City`: start sai, end đúng, EM = 0, `P = 3/4`, `R = 1`, `F1 = 2·0.75/1.75 = 0.857`.

## Bài 6 — Sliding window (stride)

Với `max_length = 384`, `stride = 128` (cách `tokenizer(..., stride=128)` hiểu: **số token overlap** giữa hai window liên tiếp): window sau bắt đầu sớm hơn điểm kết thúc của window trước 128 token context. Nếu answer rơi vào vùng overlap, nó xuất hiện ở cả hai window → đảm bảo ít nhất một window chứa trọn answer (với answer ngắn hơn 128 token). Ví dụ của đề (Window 1: `[0:384]`, Window 2: `[256:640]`, Window 3: `[512:896]`) có overlap 128 token giữa mỗi cặp liên tiếp, bước nhảy = 384 − 128 = 256 token context (đề viết "context" để chỉ độ dài window gồm cả question; thực tế một phần chỗ đó dành cho question + 3 special token nên window chứa ít token context hơn 384).
