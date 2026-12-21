# Reflection — LAB 10

**Câu hỏi:** LAB 08, LAB 09 và LAB 10 đều dùng pretrained Transformer nhưng giải quyết ba bài toán khác nhau như thế nào?

```
                    Pretrained Transformer
                    (contextual representation H ∈ ℝ^{T×d})
                               │
        ┌──────────────────────┼──────────────────────┐
        ↓                      ↓                      ↓
 [CLS] representation     Token reps h_1..h_T     Token reps h_1..h_T
   (1 vector, d)         (mỗi token 1 vector)    (mỗi context token 1 vector)
        ↓                      ↓                      ↓
  Linear(d → #class)     Linear(d → #label)       Linear(d → 2)
   softmax 1 lần         softmax cho TỪNG token   softmax theo CHIỀU VỊ TRÍ, 2 lần
        ↓                      ↓                      ↓
  Classification              NER                Start / End
     LAB 08                 LAB 09                 LAB 10
 target: 1 label/văn bản  target: 1 label/token   target: 2 chỉ số (start, end) trong T
 loss: CE trên #class     loss: CE trên #label,   loss: (CE_start + CE_end)/2 trên T vị trí
                          trung bình theo token
```

Cả ba lab dùng cùng một "backbone": một encoder Transformer đã pretrain (self-attention nhiều tầng) biến chuỗi token thành các biểu diễn ngữ cảnh `h_1..h_T`. Backbone không biết nó đang làm bài toán gì; **prediction head và dạng target** mới quyết định bài toán.

- **LAB 08 (classification):** cả văn bản chỉ cần một nhãn, nên ta lấy biểu diễn đã tổng hợp thông tin toàn câu (`[CLS]`) rồi đưa qua một lớp tuyến tính; softmax chạy trên **tập lớp**.
- **LAB 09 (NER):** mỗi token cần một nhãn riêng, nên head áp dụng cho từng `h_t`; softmax chạy trên **tập nhãn** tại mỗi vị trí. Một thách thức mới là căn chỉnh nhãn word-level với sub-word token.
- **LAB 10 (extractive QA):** đầu ra không phải một lớp hay một nhãn mỗi token mà là **một vị trí trong chuỗi đầu vào**. Head tuyến tính cho mỗi token một điểm start và một điểm end; softmax chạy trên **các vị trí token** (`P(start = i)`, `P(end = j)`), và target là hai chỉ số nguyên. Vì vậy phải đổi nhãn gốc (character span trong SQuAD) thành token span bằng `offset_mapping`, đây là phần mất công nhất của lab. Phần decode cũng khác: chọn cặp `(i, j)` thoả `i ≤ j` và độ dài tối đa, không chỉ là `argmax`.

**Điểm mình rút ra từ kết quả thực nghiệm của lab này** (xem `README.md`): vì span là đầu ra, lỗi trở nên "có cấu trúc" — nhiều dự đoán chỉ lệch ranh giới vài từ (EM = 0 nhưng F1 > 0) chứ không sai hẳn vị trí; do đó phải báo cả EM lẫn F1, và phân tích riêng wrong-start/wrong-end, những khái niệm không có ở LAB 08 (một nhãn) hay LAB 09 (nhãn từng token). Một điều nữa là head ở LAB 10 chỉ có `2 × d + 2` tham số (≈1.5k) nhưng toàn bộ chất lượng đến từ việc fine-tune backbone để biểu diễn `h_t` của token phụ thuộc cả question lẫn context: đó là chỗ pretrained Transformer khác với việc chỉ gán nhãn từng từ độc lập.

**Hạn chế nhận ra:** extractive QA chỉ chọn span có sẵn trong context đã được cung cấp; không thể trả lời khi đáp án không nằm trong văn bản hoặc cần suy luận tổng hợp nhiều đoạn, và model SQuAD 1.1 vẫn luôn trả về một span dù câu hỏi không liên quan (không có cơ chế "no answer"). Trong hệ thống thực tế ta còn không biết context nào chứa đáp án — đó là lý do cần semantic retrieval (LAB 11) và RAG (LAB 12). Mình cũng lưu ý rằng các con số trong lab này lấy từ 1 seed, 15.000 example train và 2 epoch (không train full SQuAD) nên chỉ dùng để so sánh tương đối, không phải con số tối ưu của DistilBERT.
