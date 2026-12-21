# Prediction trước experiment — LAB 10

> Viết **trước khi** chạy bất kỳ experiment nào (chưa có số liệu EM/F1 nào của lab này tại thời điểm viết).
> Mỗi mục: Prediction / Reason / Confidence (0–100%). Phần "Kiểm chứng" ở cuối file được bổ sung **sau** khi có kết quả,
> không sửa lại prediction ban đầu.

## Prediction 1 — Question và context chứa nhiều từ giống nhau nhưng chỉ một vị trí thực sự trả lời câu hỏi, model có dễ nhầm không?
- **Prediction:** Có, model sẽ dễ nhầm hơn so với trường hợp chỉ có một vị trí khớp. Lỗi thường là chọn span nằm cạnh một cụm từ trùng với question nhưng không phải câu trả lời.
- **Reason:** Pretrained Transformer dựa nhiều vào tín hiệu question–context matching. Nhiều vị trí khớp lexical tạo ra nhiều ứng viên có điểm start/end cao gần nhau; model chỉ phân biệt được nếu hiểu cấu trúc câu, mà một model nhỏ (DistilBERT) fine-tune ít epoch thì khả năng này hạn chế.
- **Confidence:** 75%

## Prediction 2 — Answer span càng dài thì boundary prediction có khó hơn không?
- **Prediction:** Có. EM sẽ giảm rõ khi answer dài (7+ từ), còn F1 giảm ít hơn EM. Answer 1 từ sẽ có EM cao nhất.
- **Reason:** Span dài có nhiều vị trí end hợp lý (thêm/bớt một mệnh đề phụ, một tính từ), nên chỉ cần lệch 1 token ở start hoặc end là EM = 0; F1 vẫn > 0 vì phần overlap lớn. Với answer ngắn, chỉ cần chọn đúng một entity (số, tên riêng) – nhưng mặt khác answer 1 từ có thể đúng entity mà sai boundary, nên mình không chắc chắn hoàn toàn.
- **Confidence:** 70%

## Prediction 3 — Context chứa nhiều thông tin không liên quan (distractor), performance thay đổi thế nào?
- **Prediction:** Performance giảm (cả EM và F1), mức giảm tăng theo số lượng và độ giống của distractor với question. Distractor "giống question" (cùng entity/cùng từ khóa) gây hại nhiều hơn distractor ngẫu nhiên.
- **Reason:** Context dài hơn nghĩa là không gian span lớn hơn (O(L²) cặp start/end), thêm nhiều ứng viên cùng loại (ví dụ nhiều con số/ngày tháng) làm softmax của start/end bị chia nhỏ. Ngoài ra với context vượt max_length còn phải chia window và có window không chứa answer.
- **Confidence:** 80%

## Prediction 4 — Chỉ đổi thứ tự một số câu trong context, giữ nguyên answer, model có bị ảnh hưởng không?
- **Prediction:** Ảnh hưởng nhẹ (EM giảm vài điểm), không bị sụp đổ. Nếu câu bị đổi chứa coreference (it, he, this…) hoặc quan hệ thời gian thì bị ảnh hưởng nhiều hơn.
- **Reason:** Model dùng positional embedding nên có biết thứ tự, nhưng answer phần lớn nằm gọn trong một câu và được xác định bởi các từ gần nó, nên xáo thứ tự câu ít phá vỡ thông tin cục bộ. Chỉ các câu phụ thuộc vào câu trước mới bị mất ngữ cảnh.
- **Confidence:** 65%

## Prediction bổ sung (cho các experiment của lab)

| # | Câu hỏi | Prediction | Confidence |
|---|---|---|---|
| 5 | Tăng `max_length` 128 → 256 → 384 có luôn cải thiện không? | 128 → 256 cải thiện rõ (vì ở 128 nhiều answer bị cắt khỏi window, phải dùng nhiều window hơn). 256 → 384 cải thiện rất ít hoặc không đáng kể, trong khi thời gian train/inference tăng. Vậy **không luôn luôn** cải thiện. | 70% |
| 6 | Baseline keyword overlap so với DistilBERT fine-tune | Baseline EM thấp (< 15%), F1 khoảng 20–30%; DistilBERT fine-tune đạt EM ~70+%, F1 ~80+% (dù chỉ train trên một phần SQuAD). | 80% |
| 7 | Có bao nhiêu example EM = 0 nhưng F1 > 0? | Khá nhiều (khoảng 10–15% tổng số câu), chủ yếu do lệch boundary 1–2 từ (thêm/bớt mạo từ, đơn vị, từ bổ nghĩa). | 75% |
| 8 | Question có overlap thấp với câu chứa answer (paraphrase) | Performance thấp hơn nhóm overlap cao, vì model vẫn dựa phần lớn vào lexical overlap. Chênh lệch EM khoảng 10–20 điểm. | 70% |
| 9 | Wrong start vs wrong end | Số lỗi wrong end ≥ số lỗi wrong start: kết thúc span khó xác định hơn (không có dấu hiệu rõ ràng như điểm bắt đầu của một entity). | 55% |
| 10 | Model xử lý "no answer" thế nào khi chỉ train SQuAD 1.1? | Luôn trả về một span (không có cơ chế từ chối); với câu hỏi không liên quan vẫn trả span với confidence thấp hơn. | 85% |

---

## Kiểm chứng (bổ sung SAU khi chạy `qa_finetuning.ipynb`; prediction ở trên giữ nguyên, không sửa)

Tất cả số liệu từ model chính (DistilBERT, 15.000 example train, 2 epoch, 1 seed) trên SQuAD v1.1 dev; xem `README.md`, `results.csv`, `error_analysis.md`.

| # | Prediction ban đầu | Kết quả thực tế | Đánh giá |
|---|---|---|---|
| 1 | Nhiều từ trùng question → model dễ nhầm | Không có thí nghiệm riêng cho đúng tình huống này. Gián tiếp: 50.9% lỗi là `disjoint` (chọn sai vị trí), nhiều ví dụ là distractor cùng loại (nhiều con số/entity trong một câu, xem `error_analysis.md` mục 4); từ trùng question còn kéo span lệch (`friendship and reunion` cho câu `instead of friendship`). EM tăng từ 53.8 (overlap 0–25%) lên 74.1 (75–100%). | Ủng hộ về định tính, chưa kiểm tra trực tiếp |
| 2 | Answer càng dài, boundary càng khó; EM giảm mạnh hơn F1 | EM theo độ dài answer: 72.3 (1 từ) → 69.5 (2–3) → 61.3 (4–6) → 39.5 (7+); F1: 78.3 → 78.5 → 76.3 → 62.4. | Đúng (chiều hướng); F1 giảm ít hơn EM ở 4–6 từ, nhưng giảm mạnh ở 7+ |
| 3 | Distractor làm performance giảm; distractor cùng chủ đề hại hơn | Thêm 1/3/6 câu distractor: EM giảm 0.6/1.1/2.9 (cùng bài), 0.5/2.5/3.1 (bài khác). | Chiều hướng đúng nhưng mức giảm nhỏ hơn dự đoán; phần "cùng chủ đề hại hơn" **không được ủng hộ** (bài khác hại bằng hoặc hơn) |
| 4 | Xáo thứ tự câu ảnh hưởng nhẹ | EM 65.93 → 63.80 (−2.1), F1 −1.8 (n = 1.500 câu). | Đúng (ảnh hưởng nhẹ) |
| 5 | 128→256 cải thiện rõ, 256→384 ít | EM: 64.92 (128), 64.53 (256), 66.51 (384). 128→256 **không** cải thiện (−0.4), 256→384 +2.0. | **Sai** ở nửa đầu (kỳ vọng ở 128 nhiều answer bị cắt; thực tế sliding window giảm mất mát). "Không luôn luôn cải thiện" thì đúng |
| 6 | Baseline EM < 15, F1 20–30; fine-tune EM 70+, F1 80+ | Baseline EM 17.5, F1 27.9; fine-tuned EM 66.5, F1 76.7. | Baseline EM cao hơn dự đoán một chút; fine-tuned thấp hơn dự đoán (chỉ 15k example × 2 epoch, không phải train full SQuAD) |
| 7 | EM=0 & F1>0 khoảng 10–15% | 19.5% tổng (2.062/10.570); chiếm 58% các câu EM=0. | Đánh giá thấp (hiện tượng phổ biến hơn dự đoán) |
| 8 | Overlap thấp kém hơn overlap cao 10–20 điểm EM | 20.3 điểm EM giữa nhóm 75–100% (74.1) và 0–25% (53.8). | Đúng (sát cận trên của khoảng dự đoán); là tương quan, không phải nhân quả |
| 9 | wrong end ≥ wrong start | chỉ sai start 789 vs chỉ sai end 652 (tổng 2.888 vs 2.751). | **Sai nhẹ** (ngược chiều, chênh nhỏ, 1 seed) |
| 10 | SQuAD 1.1 model luôn trả về một span, kể cả câu hỏi không liên quan | Đúng. `document_qa.py` trả `Hanoi is the capital of Vietnam` (p=0.37) cho `What is the capital of Japan?`, và `Google` (p=0.002) cho câu hỏi World Cup. Ngưỡng xác suất 0.3 chỉ bắt được câu thứ hai, bỏ sót câu đầu. | Đúng; ngưỡng confidence không phải bộ phát hiện no-answer đáng tin |
