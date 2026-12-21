# Error analysis — LAB 10 (DistilBERT fine-tune, `max_length=384`)

> Dữ liệu: dự đoán của model chính trên toàn bộ SQuAD v1.1 dev (10.570 câu) — `artifacts/test_preds_384.json`; 28 mẫu lỗi ở dưới được chọn **ngẫu nhiên có seed** (seed 42) trong từng nhóm và lưu ở `error_samples.csv` (cùng với đoạn context quanh gold/pred).
> Gold = gold answer có F1 cao nhất với prediction (SQuAD dev có 1–5 gold/câu, nên có khi các gold khác nhau về biên).
> Cột "Loại lỗi" và "Giải thích" là **diễn giải của mình sau khi đọc từng ví dụ**; các giải thích về *nguyên nhân* là giả thuyết, chưa được kiểm chứng bằng thí nghiệm riêng. 28 mẫu là mẫu nhỏ → các nhận xét về tần suất loại lỗi trong mẫu **không** đại diện cho cả 3.540 câu lỗi (chỉ các con số "thống kê toàn bộ" ở mục 1 là đếm trên toàn bộ test).

## 1. Thống kê toàn bộ test (đếm tự động trên 10.570 câu)

| | Số câu | Ghi chú |
|---|---|---|
| EM = 1 | 7.030 (66.5%) | |
| EM = 0 | 3.540 (33.5%) | |
| ... trong đó F1 > 0 | 2.062 | span chồng lên gold (EM=0, F1>0) |
| ... trong đó F1 = 0 | 1.478 | gần như đều là `disjoint` (1.456) |

Phân loại theo char span so với gold gần nhất (trong 3.540 câu EM=0):

| Loại | Số câu | % |
|---|---|---|
| `wrong_end`: start đúng, end sai | **652** | 18.4% |
| `wrong_start`: end đúng, start sai | **789** | 22.3% |
| `overlap_both_wrong`: cả hai sai nhưng span giao gold | 297 | 8.4% |
| `disjoint`: span không giao gold | 1.802 | 50.9% |

- **# wrong start** (start sai, bất kể end) = 2.888; **# wrong end** (end sai, bất kể start) = 2.751.
- Chỉ sai một đầu: wrong start 789 vs wrong end 652 (hơn ~21%).
- Hướng lệch: ở nhóm `wrong_end`, prediction **dài hơn** gold ở 434/652 (66.6%), **ngắn hơn** 201/652 (30.8%); ở nhóm `wrong_start`, dài hơn 517/789 (65.5%), ngắn hơn 254/789 (32.2%). Nghĩa là cả hai đầu đều lệch chủ yếu theo hướng *over-extend* (kéo span dài hơn gold: thêm bổ nghĩa, đơn vị, cả mệnh đề).
- Theo độ dài answer (`answer_length_analysis.png`): tỉ lệ `overlap_both_wrong` tăng từ ~6–7% (1–3 từ) lên 15% (7+ từ).

### Giả thuyết về wrong start vs wrong end

Mình đã dự đoán trước (prediction 9) là wrong end ≥ wrong start. **Kết quả ngược chiều nhẹ**: wrong start (789 / 2.888) nhỉnh hơn wrong end (652 / 2.751). Mức chênh nhỏ (5% theo tổng, 21% theo "chỉ sai một đầu") và chỉ từ một lần train với một seed, nên mình không kết luận mạnh. Các giả thuyết (đều **chưa kiểm chứng**):

1. **Over-extension về bên trái.** Nhiều ví dụ start sai là model kéo start về phía trước để bao thêm từ bổ nghĩa/định lượng đứng ngay trước answer (`Just under 540,800`, `government-set curriculum standards`, `cattle and citrus`), rồi lại chốt end đúng. Start là vị trí khó vì trước một entity/số thường có nhiều từ phụ "có vẻ thuộc về answer", trong khi quy ước gold của SQuAD (và của các annotator khác nhau) không nhất quán.
2. **Model tránh lặp từ của question ở phía phải.** Với wrong end, nhiều ví dụ model *dừng sớm* ngay trước các từ đã có trong question (`Cretaceous–Paleogene` bỏ `extinction event`, `twice` bỏ `the thrust`) — gợi ý model đã học "answer thường không lặp lại question". Cần thí nghiệm riêng (ví dụ mask từ question) mới xác nhận.
3. **Hai head độc lập.** Loss là tổng hai cross-entropy độc lập nên không có ràng buộc trực tiếp giữa start và end; ràng buộc chỉ xuất hiện lúc decode (`end ≥ start`, độ dài ≤ 30), nên model có thể "đúng một nửa". 1.802 trường hợp `disjoint` cho thấy phần lớn lỗi thật ra không phải boundary mà là chọn nhầm vị trí.

## 2. Wrong start — 8 ví dụ

| # | Question | Gold | Prediction | Loại lỗi | Giải thích |
|---|---|---|---|---|---|
| 1 | Which fort was rebuilt in 1964? | Fort Caroline | St. Augustine's position as the most important settlement in Florida was solidified. The location of Fort Caroline | wrong start + long span (17 từ) | End đúng nhưng start bị kéo về đầu câu: bao cả mệnh đề trước đó. Đối tượng *đúng* nằm cuối câu, còn đầu câu có entity khác (St. Augustine) cùng chủ đề "fort". Chênh lệch F1 = 0.24. |
| 2 | Who recovered Tolbert's fumble? | Danny Trevathan \| Stewart | Mike Tolbert lost a fumble while being tackled by safety Darian Stewart | wrong start, distractor, question ambiguity | Span bắt đầu từ chính entity trong question (`Mike Tolbert`) và kết thúc ở `Stewart` (trùng một gold phụ — annotator khác chọn `Stewart`). Câu có hai người ("lost… by Stewart", "Trevathan recovered") nên model bị distractor; từ `recovered` là then chốt nhưng đứng sau. |
| 3 | What government set standards do all schools have to meet? | curriculum \| curriculum standards | government-set curriculum standards | wrong boundary (từ trùng question) | `government-set` đã xuất hiện (dạng `government set`) trong question; model kéo start về để bao cả cụm danh từ. F1 = 0.8; một gold (`curriculum standards`) chỉ khác 1 từ → lỗi do không nhất quán của annotation. |
| 4 | Outside of livestock, what else was considered a major industry in the agriculture regions? | citrus | cattle and citrus | wrong start, partial answer, negation | Question loại trừ `livestock` nhưng `cattle` là livestock; model không dùng được "Outside of" để loại `cattle` (cần suy luận phủ định). End đúng. |
| 5 | Where did the world's first railway journey terminate? | Abercynon \| Abercynon in south Wales | Pen-y-darren ironworks, near Merthyr Tydfil to Abercynon in south Wales | wrong start, multiple plausible spans | Câu mô tả cả điểm đi và điểm đến trong một cụm (`from X to Y`); model lấy toàn bộ tuyến thay vì chỉ điểm đến sau `to`. End khớp. |
| 6 | How many students were enrolled in public schools in Victoria? | 540,800 | Just under 540,800 | wrong start (boundary, qualifier) | Gold bỏ cụm định lượng `Just under`, model bao cả. Cả hai cách chọn đều hợp lý → EM=0 nhưng F1=0.5. |
| 7 | How many students does the University of Chicago have enlisted? | 5,000 \| around 15,000 \| 15,000 | 5,000 students in the College and around 15,000 | multiple plausible spans, question ambiguity | Câu gốc chứa hai con số (College: 5,000; overall: 15,000); question `have enlisted` không nói rõ. Model gộp cả hai thành một span thay vì chọn một. |
| 8 | What use was suggested for the system | use in the ARPANET \| ARPANET | in the ARPANET | wrong start (boundary, annotation) | Ba gold khác biên: `use in the ARPANET`, `ARPANET`; sau normalize `in the arpanet` → `in arpanet` khác cả hai nên EM = 0 (F1 = 0.8). Lỗi một phần do EM nghiêm ngặt, một phần do annotation không nhất quán. |

## 3. Wrong end — 8 ví dụ

| # | Question | Gold | Prediction | Loại lỗi | Giải thích |
|---|---|---|---|---|---|
| 1 | Who did Shirley leave at Oswego? | garrisons | garrisons at Oswego, Fort Bull | wrong end (over-extend) | Start đúng; model kéo end qua cả danh sách địa điểm (`at Oswego, Fort Bull`). `Oswego` còn là từ trùng question nên có thể bị kéo theo bởi lexical match. |
| 2 | In what book did Betty Meggers describe the idea of the Amazon being sparsely populated? | Amazonia: Man and Culture in a Counterfeit Paradise | Amazonia | wrong end (dừng sớm), tokenization/dấu câu | Tên sách chứa dấu `:`; tokenizer tách `:` thành token riêng và model chốt end ngay trước đó (`amazon ##ia`). Title dài (8 từ) → EM rất khó. |
| 3 | What extinction event might have created some conditions allowing the expansion of the amazon rainforest? | Cretaceous–Paleogene extinction event \| dinosaurs | Cretaceous–Paleogene | wrong end (dừng sớm), từ trùng question | Model bỏ `extinction event` — hai từ đã có sẵn trong question. Tên được tokenizer tách vụn (`pale ##ogen ##e`, `–`) càng làm khó. |
| 4 | How much thrust was estimated for the translunar flight? | twice the thrust \| twice the thrust required | twice | wrong end (partial answer) | Cùng kiểu: model dừng ngay trước `the thrust` (từ có trong question). Chọn `twice` là một phần đúng (F1 = 0.67). |
| 5 | Where would profits go in this new company? | ⅓ to Tesla, ⅓ to Peck and Brown, and ⅓ to fund development | ⅓ | wrong end, long answer / multiple plausible spans | Answer liệt kê 3 phần (13 từ). Model chỉ lấy `⅓` đầu tiên (F1 = 0.14). `⅓` là token hợp lệ trong vocab nên không phải lỗi tokenization; đây là câu hỏi cần cả danh sách. |
| 6 | For which Doctor did Keff McCulloch provide the theme? | Seventh \| the Seventh Doctor | Seventh Doctor's era | wrong end (over-extend) | Start đúng nhưng model kéo end qua `Doctor's era` — `Doctor` đã có trong question. Với gold `the Seventh Doctor`, đây chỉ lệch phần đuôi (`'s era`). |
| 7 | Who was one of the earliest examples of Civil Disobedience against? | the British \| British \| Egyptians against the British occupation in the 1919 Revolution. \| ... | Egyptians | question ambiguity, wrong role | Gold gần nhất là cả mệnh đề, nên được tính là `wrong_end`. Thực chất model trả lời *chủ thể* (`Egyptians`) trong khi question hỏi *đối tượng bị chống* (`the British`): nhầm vai ngữ nghĩa, và question diễn đạt mơ hồ ("one of the earliest examples ... against?"). |
| 8 | What educational study did Luther start to pursue and immediately drop? | law | law school | wrong end (over-extend) | Boundary lệch 1 từ (`school`), F1 = 0.67; cả hai đều chấp nhận được về nghĩa, nhưng EM không chấp nhận. |

## 4. Wrong span — 12 ví dụ (4 `overlap_both_wrong` + 8 `disjoint`)

| # | Question | Gold | Prediction | Loại lỗi | Giải thích |
|---|---|---|---|---|---|
| 1 | The paternity of which of Genghis Khan's sons was disputed? | Jochi | Jochi was particularly contentious because of the seniority of Jochi among the brothers | wrong boundary (cả hai đầu), long span | Span (187–274) chứa gold (250–255, lần nhắc `Jochi` thứ hai) bên trong, trải từ lần nhắc đầu đến lần nhắc sau, 13 từ. Model chọn đúng entity nhưng không "cắt" lại thành 1 từ: có hai mention trùng text. |
| 2 | Since 2005, what is the gender of Doctor Who's primary traveling companion? | female | the Doctor generally travels with a primary female companion, who occupies a larger narrative role | wrong boundary, long span (15 từ) | Answer là một tính từ nằm giữa cụm; model lấy cả mệnh đề chứa nó (F1 = 0.15). Question không giống bất kỳ cụm entity nào — loại câu trả lời "thuộc tính" hiếm hơn tên/số. |
| 3 | What did Albrecht need the indulgences to pay for? | papal dispensation \| pay off a papal dispensation for his tenure | revenue from the indulgences to pay off a papal dispensation | wrong boundary (cả hai), partial answer | Start kéo về `revenue from the indulgences` (từ trùng question), end dừng sớm hơn một gold (`... for his tenure`) nhưng khớp gold khác ở phần `papal dispensation`. F1 = 0.53. |
| 4 | What is the smallest number of Bolivians it's estimated live in Newcastle? | 500 | between 500 and 2,000 | partial answer, cần suy luận | Question hỏi cận dưới ("smallest number") của một khoảng; model trả về cả khoảng. Extractive QA không thể "chọn một đầu mút" nếu mô hình không hiểu `smallest` → span đúng nằm trong span dự đoán (F1 = 0.4). |
| 5 | What causes strain in structures? | stress tensor \| deformations \| The stress tensor | tensile stresses and compressions | distractor | Cả span gold lẫn span dự đoán cùng nằm trong một câu; model lấy danh từ cuối câu (`tensile stresses and compressions`) thay vì chủ ngữ `The stress tensor`. F1 = 0 (không giao). |
| 6 | What is the most critical resource measured to in assessing the determination of a Turing machine's ability to solve any given set of problems? | time | f(n) | long question, distractor | Question dài và diễn đạt xa context (overlap 0.29). Model chọn một ký hiệu `f(n)` ở câu sau (`operate within time f(n)`); answer `time` là từ đơn thường ở câu trước. |
| 7 | What did Jamukha request from Temüjin instead of friendship? | a noble death | friendship and reunion | distractor, negation (`instead of`) | Model chọn đúng cụm bị question loại trừ (`friendship`) — lỗi lexical match: từ của question xuất hiện trong context ngay cạnh vị trí ứng viên và bị kéo theo, không hiểu `instead of`. |
| 8 | Warsaw Summer Jazz Days is one of the many what hosted by Warsaw? | festivals \| events | Jazz Jamboree | wrong answer type, distractor | Question hỏi *loại* (`many what`), model trả một *tên riêng* trong danh sách sự kiện ở câu sau (`Jazz Jamboree`) — cạnh cụm `Warsaw Summer Jazz Days` trong context. |
| 9 | What is economic liberalism one of the causes of? | economic inequality | business regulation | wrong span (đảo quan hệ), multiple plausible spans | Overlap = 1.0 (toàn bộ từ của question có trong câu), nhưng câu nói `liberalism and the reduction of business regulation ... as one of the causes of economic inequality`; model lấy `business regulation` (cùng câu, đứng trước) thay vì hậu quả sau `causes of`. Overlap cao không đảm bảo đúng. |
| 10 | How old was Newton in Super Bowl 50? | 26 | 13 years and 48 days | distractor (nhiều số cùng loại), multiple plausible spans | Câu chứa 3 con số tuổi (`13 years and 48 days`, `39`, `26`); đáp án nằm trong ngoặc ở cuối. Model chọn con số xuất hiện đầu tiên. |
| 11 | What powered Tesla's high energy terminal vacuum tube? | Tesla Coil | no target electrode | wrong span, distractor | Câu mô tả `no target electrode and that worked from the output of the Tesla Coil`; model chọn cụm nằm trước `worked from`. Cần hiểu quan hệ `worked from the output of X` → X. |
| 12 | How soon after the cabin fire incident did NASA create its accident review board? | immediately | "deficiencies existed in Command Module design, workmanship and quality control | answer type hiếm, distractor, wrong sentence | Gold là một trạng từ đơn (`immediately`) ở câu đầu; model chọn một trích dẫn dài ở câu sau (10 từ) — hoàn toàn khác loại với câu hỏi `how soon`. |

Cả ba nhóm (start/end/span) đều có ≥ 5 mẫu như yêu cầu của đề (8 / 8 / 12).

## 5. Tổng hợp nhận xét

- **Một nửa lỗi (50.9%) là chọn sai vị trí hẳn (`disjoint`), không phải lệch biên.** Trong mẫu: distractor cùng loại (nhiều con số/entity), nhầm vai ngữ nghĩa (Egyptians vs British), bỏ qua phủ định (`Outside of`, `instead of`), question hỏi loại (`what`, `how soon`) nhưng model chọn tên riêng.
- **Gần một nửa lỗi còn lại là lỗi biên (wrong start/end/overlap: 1.738 câu; F1 trung bình của toàn bộ nhóm EM=0 & F1>0 là 0.52)**: chủ yếu over-extend thêm bổ nghĩa/định lượng; EM đánh 0 nhưng về nghĩa thường đúng — đây chính là lý do cần báo cả F1.
- **Một phần lỗi là do annotation/metric chứ không do model**: SQuAD dev có nhiều gold khác biên (`ARPANET` / `use in the ARPANET`) và normalization của EM bỏ mạo từ/dấu câu nhưng không bỏ giới từ (`in`).
- **Loại lỗi không thấy** trong 28 mẫu: `truncation`, `insufficient context` thật sự (SQuAD 1.1 luôn có answer trong context), và `tokenization` chỉ xuất hiện như yếu tố phụ (tên sách có dấu `:`, tên chia nhỏ `pale ##ogen ##e`); lỗi mid-token thuần túy chiếm rất ít (xem `tokenizer_alignment.ipynb`, ≈0.8% window).
- **Hạn chế của phân tích**: chỉ 1 seed, 1 model (DistilBERT, 15.000 example, 2 epoch), 28 mẫu đọc tay; các "giải thích" là diễn giải cá nhân, không kiểm chứng bằng ablation.
