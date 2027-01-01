# Calculations — LAB 04: Text Classification

> Bản gõ lại từ bài viết tay: [p1.jpg](caculations/p1.jpg), [p2.jpg](caculations/p2.jpg). Các dòng **Đề** trích từ đề bài.

## 5. Representation

**Đề:** Hai classifier giống nhau nhưng representation khác nhau có cho kết quả giống nhau không?

Hai classifier giống nhau nhưng representation khác nhau thì có thể cho ra 2 kết quả khác nhau.

Prediction trước khi chạy đối với TF-IDF và Average Word2Vec:

- **TF-IDF:** tập trung biểu diễn đoạn văn bằng các token quan trọng trong corpus.
- **Avg W2V:** tổng hợp, trung bình với trọng số ngang nhau giữa mọi biểu diễn của các tokens.

⇒ 2 tiêu chí, cách thức biểu diễn khác nhau → 2 vectors khác nhau.

Vì vậy 1 thuật toán classifier không thể đảm bảo ra cùng 1 kết quả.

## 6. Bài 1 — Binary classification

$x = [1, 2, 0]$, $w = [0.5, -0.2, 0.4]$, $b = 0.1$

$$z = w^T x + b = 0.1 + 0.1 = 0.2$$

$$\sigma(z) = \frac{1}{1 + e^{-z}} \approx 0.550$$

Vì vậy $P(y=1|x) \approx 0.550$.

## 7. Bài 2 — Prediction threshold

$P(y=1|x) = 0.72$

- Với threshold $\tau = 0.5$, model dự đoán $C = 1$.
- Với threshold $\tau = 0.8$, model dự đoán $C = 0$.

**Precision:** trong những cái model đoán 1, có bao nhiêu % thực sự là 1.

**Recall:** trong những cái thực sự là 1, model đoán được bao nhiêu %.

Nếu tăng threshold ($\tau$), model sẽ cẩn trọng hơn trong việc dự đoán 1 ⇒ Precision ↑ và Recall ↓.

Ngược lại với giảm threshold (Precision ↓ và Recall ↑).

## 8. Bài 3 — Confusion matrix

**Đề:** TP = 80, FN = 20, FP = 10, TN = 90.

| | Predict 1 | Predict 0 |
|---|:-:|:-:|
| **Actual 1** | TP | FN |
| **Actual 0** | FP | TN |

$$Precision = \frac{TP}{TP + FP} = 0.889$$

$$Recall = \frac{TP}{TP + FN} = 0.8$$

$$F_1 = \frac{2 \cdot P \cdot R}{R + P} = 0.842$$

Nếu đây là bài toán phát hiện spam (quy ước 1: không spam, 0: spam):

- **FP:** model chọn không spam trong khi thực sự là spam.
- **FN:** model chọn spam khi thực sự là không spam.

## 9. Bài 4 — Accuracy trap

**Đề:** 950 negative, 50 positive; model dự đoán mọi sample → negative, accuracy = 95%. Model này có thực sự tốt không?

Xét thêm metric Precision và Recall (F1 nữa).

Precision = 95%, Recall = 0%, $F_1 = \dfrac{2PR}{P + R} = 0$.
