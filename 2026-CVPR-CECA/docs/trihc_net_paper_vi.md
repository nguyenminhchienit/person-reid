# TriHC-Net: Mạng Căn Chỉnh Nhất Quán Tam Giác Lai cho Truy Hồi Người Từ Văn Bản Sang Ảnh

## Tóm Tắt

Truy hồi người từ mô tả văn bản sang ảnh là một bài toán đa phương thức có độ khó cao, trong đó mô hình cần tìm đúng ảnh người tương ứng với một câu truy vấn tự nhiên. Thách thức chính đến từ sự không đầy đủ của mô tả, nhiễu thuộc tính, sai lệch giữa từ ngữ và vùng ảnh, cũng như các chi tiết nhận dạng nhỏ nhưng quan trọng như màu sắc, phụ kiện, kiểu quần áo hoặc dáng người. Trong bài báo này, chúng tôi đề xuất **TriHC-Net** (*Triangular Hybrid Consistency Network*), một kiến trúc căn chỉnh ảnh-văn bản sử dụng tín hiệu dẫn ngữ nghĩa phụ trợ và cơ chế trọng số tin cậy lai.

TriHC-Net gồm ba thành phần chính: **Semantic Guidance Fusion** để kết hợp đặc trưng ảnh với đặc trưng dẫn ngữ nghĩa, **Dual-Stream Context Refinement** để tinh chỉnh biểu diễn ảnh và văn bản theo ngữ cảnh chéo, và **Hybrid Evidence Weighting** để điều chỉnh mức đóng góp của từng mẫu huấn luyện dựa trên cả độ tin cậy toàn cục lẫn độ nhất quán token-level. Thay vì chỉ dựa vào xác suất khớp toàn cục, phương pháp đề xuất kiểm tra sự nhất quán tam giác giữa ba nguồn bằng chứng: đoạn dẫn ngữ nghĩa, truy vấn văn bản và các patch ảnh. Độ nhất quán này được đo bằng độ chồng lấp Bhattacharyya giữa đường tương ứng trực tiếp Semantic-Query và đường gián tiếp Semantic-Image-Query. Cơ chế này giúp mô hình giảm ảnh hưởng của các tín hiệu không được ảnh xác nhận, đồng thời giữ độ ổn định của huấn luyện nhờ trọng số lai với confidence toàn cục.

## 1. Giới Thiệu

Bài toán truy hồi người từ văn bản sang ảnh yêu cầu hệ thống xếp hạng một tập ảnh ứng viên theo mức độ phù hợp với mô tả truy vấn. Khác với phân loại thông thường, mô hình không chỉ cần nhận biết danh tính hoặc lớp đối tượng, mà còn phải hiểu quan hệ giữa các thuộc tính thị giác và ngôn ngữ. Một truy vấn có thể nhắc đến áo màu đỏ, quần tối màu, túi xách, tóc dài hoặc hướng nhìn; tuy nhiên không phải mọi thuộc tính đều rõ ràng trong ảnh. Vì vậy, mô hình cần một cơ chế để đánh giá mức độ đáng tin cậy của từng tín hiệu căn chỉnh.

Các mô hình ảnh-văn bản hiện đại thường dựa vào một bộ mã hóa chung để đưa ảnh và văn bản về cùng không gian biểu diễn. Cách tiếp cận này hiệu quả, nhưng vẫn còn hạn chế khi mô tả chứa thông tin mơ hồ hoặc khi các token quan trọng trong câu không được liên kết chắc chắn với vùng ảnh. Một hướng tự nhiên là bổ sung một đoạn dẫn ngữ nghĩa phụ trợ, đóng vai trò cầu nối giữa ảnh và truy vấn. Tuy nhiên, nếu dùng tín hiệu dẫn này một cách trực tiếp, mô hình có thể bị ảnh hưởng bởi các chi tiết không được ảnh xác nhận.

TriHC-Net được thiết kế để giải quyết vấn đề này. Thay vì xem tín hiệu dẫn ngữ nghĩa là luôn đúng, mô hình đánh giá nó qua một quan hệ tam giác:

```text
Semantic guide <-> Query tokens
Semantic guide <-> Image patches <-> Query tokens
```

Nếu một token trong đoạn dẫn vừa khớp với truy vấn, vừa có đường giải thích hợp lý thông qua patch ảnh, token đó được xem là đáng tin cậy hơn. Nếu nó chỉ khớp với truy vấn nhưng không được ảnh xác nhận, trọng số của nó giảm xuống. Nhờ đó, TriHC-Net có thể khai thác tín hiệu phụ trợ mà không làm mất ổn định quá trình huấn luyện.

## 2. Công Trình Liên Quan

### 2.1 Truy Hồi Người Từ Văn Bản

Truy hồi người từ văn bản được hình thành như một bài toán tìm kiếm ảnh người bằng mô tả ngôn ngữ tự nhiên. Công trình khởi đầu của Li và cộng sự xây dựng bộ dữ liệu CUHK-PEDES và đặt nền móng cho hướng học biểu diễn chung giữa ảnh người và câu mô tả [1]. Khác với truy hồi ảnh-văn bản tổng quát, bài toán này có độ khó cao hơn vì mọi ảnh trong gallery đều thuộc cùng một lớp ngữ nghĩa là người; do đó mô hình phải phân biệt các khác biệt nhỏ như màu áo, phụ kiện, kiểu tóc, dáng đứng hoặc vật thể đang mang theo.

Các phương pháp ban đầu thường dựa vào dual encoder để ánh xạ ảnh và văn bản vào cùng không gian embedding, sau đó tối ưu bằng các mục tiêu đối sánh toàn cục. Cách tiếp cận này đơn giản và hiệu quả ở mức câu-ảnh, nhưng thường yếu khi mô tả chứa nhiều thuộc tính cục bộ hoặc khi một số chi tiết trong câu không xuất hiện rõ trong ảnh. Vì vậy, các hướng nghiên cứu gần đây chuyển dần từ matching toàn cục sang matching đa mức, kết hợp tín hiệu câu, token, patch và vùng người.

### 2.2 Học Biểu Diễn Ảnh-Văn Bản Quy Mô Lớn

Sự xuất hiện của các mô hình tiền huấn luyện ảnh-văn bản như CLIP [2] giúp cải thiện đáng kể chất lượng không gian biểu diễn chung. Thay vì học từ đầu trên một tập dữ liệu người tương đối nhỏ, mô hình có thể kế thừa khả năng liên kết khái niệm thị giác và ngôn ngữ từ dữ liệu lớn. Tuy nhiên, biểu diễn tiền huấn luyện tổng quát không tự động giải quyết được mọi sai lệch trong truy hồi người: các thuộc tính nhận dạng thường rất mịn, nhiều câu mô tả có thể mơ hồ, và các chi tiết như túi xách hoặc giày dép có thể bị che khuất trong ảnh.

Do đó, chỉ dùng contrastive learning toàn cục thường chưa đủ. Mô hình cần thêm cơ chế căn chỉnh cục bộ hoặc tinh chỉnh theo ngữ cảnh để nối các token mô tả với các vùng ảnh tương ứng. Điều này đặc biệt quan trọng trong các bộ dữ liệu thực tế như RSTPReid, nơi ảnh được thu từ nhiều camera, góc nhìn, điều kiện ánh sáng và bối cảnh khác nhau.

### 2.3 Căn Chỉnh Cục Bộ Và Tương Tác Token-Level

Một nhóm phương pháp tập trung vào việc tăng cường tương tác giữa token văn bản và vùng ảnh. IRRA của Jiang và Ye [3] khai thác quan hệ ngầm giữa token thị giác và token ngôn ngữ để cải thiện matching ảnh-văn bản mà không cần giám sát bộ phận bổ sung. DSSL của Zhu và cộng sự [4] lại nhấn mạnh việc tách thông tin người khỏi bối cảnh xung quanh, cho thấy nhiễu nền có thể ảnh hưởng đáng kể đến truy hồi người bằng văn bản.

Các hướng này cho thấy fine-grained alignment là cần thiết, nhưng vẫn còn một câu hỏi mở: khi có thêm tín hiệu dẫn ngữ nghĩa phụ trợ, mô hình nên tin vào tín hiệu đó đến mức nào? Nếu tín hiệu phụ trợ phù hợp với truy vấn nhưng không được vùng ảnh xác nhận, việc dùng nó trực tiếp có thể làm lệch quá trình học. Ngược lại, nếu bỏ qua hoàn toàn tín hiệu này, mô hình mất đi một nguồn ngữ nghĩa cô đọng có thể giúp ổn định căn chỉnh.

### 2.4 Trọng Số Tin Cậy Cho Căn Chỉnh Đa Phương Thức

TriHC-Net đi theo hướng đánh giá độ tin cậy của tín hiệu phụ trợ thay vì xem nó là luôn đúng. Khác với các hướng dựa vào sinh lại mô tả, bộ nhớ mẫu, prototype danh tính, hoặc re-ranking ở inference, mô hình chỉ dùng các đặc trưng token có sẵn trong batch huấn luyện. Độ tin cậy được ước lượng bằng cách so sánh hai đường bằng chứng: đường trực tiếp giữa semantic guide và query, và đường gián tiếp đi qua image patches.

Cách đặt vấn đề này giúp TriHC-Net kế thừa ưu điểm của global alignment và token-level alignment, đồng thời bổ sung một tiêu chí nhất quán tam giác để giảm tác động của tín hiệu phụ trợ thiếu căn cứ thị giác.

## 3. Tổng Quan Kiến Trúc

TriHC-Net nhận ba đầu vào trong quá trình huấn luyện:

```text
I: ảnh người
Q: truy vấn văn bản
G: đoạn dẫn ngữ nghĩa phụ trợ
```

Kiến trúc gồm bốn khối xử lý:

1. **Shared Vision-Language Encoder** mã hóa ảnh, truy vấn và đoạn dẫn ngữ nghĩa vào cùng không gian biểu diễn.
2. **Semantic Guidance Fusion** điều biến đặc trưng ảnh bằng đoạn dẫn ngữ nghĩa, tạo biểu diễn ảnh có điều kiện trước khi tính các mục tiêu căn chỉnh.
3. **Dual-Stream Context Refinement** tinh chỉnh đặc trưng ảnh và văn bản bằng attention theo ngữ cảnh chéo.
4. **Hybrid Evidence Weighting** tạo trọng số tin cậy cho loss căn chỉnh dựa trên confidence toàn cục và consistency token-level.

Ở mức tổng quát, pipeline huấn luyện có dạng:

```text
I, Q, G
  -> shared encoder
  -> global representations
  -> refined representations
  -> global alignment loss + refined alignment loss
  -> hybrid evidence weighting loss
```

Trong suy luận, mô hình chỉ cần tính embedding ảnh và embedding truy vấn, sau đó dùng độ tương đồng cosine để xếp hạng. Các nhánh đánh giá consistency chỉ được dùng trong huấn luyện.

## 4. Biểu Diễn Đầu Vào

Sau khi đi qua bộ mã hóa ảnh-văn bản, ta thu được:

```text
V in R[B, Nv, D]: image token features
T in R[B, Nt, D]: query token features
S in R[B, Ns, D]: semantic-guide token features
```

Trong đó:

```text
B  : batch size
Nv : số image tokens
Nt : số query tokens
Ns : số semantic-guide tokens
D  : chiều embedding chung
```

Các đặc trưng toàn cục được lấy tại token đại diện:

```text
v_g: image global feature
t_g: query global feature
s_g: semantic-guide global feature
```

Các token đặc biệt không mang nội dung được loại khỏi nhánh consistency:

```text
text mask  : loại padding, BOS, EOS
image mask : loại CLS, giữ lại patch tokens
```

Việc loại bỏ các token đặc biệt giúp phép đo consistency tập trung vào nội dung thật, thay vì các vector toàn cục vốn chỉ đóng vai trò đại diện câu hoặc ảnh.

## 5. Semantic Guidance Fusion

Đoạn dẫn ngữ nghĩa phụ trợ cung cấp một góc nhìn cô đọng về đối tượng trong ảnh. Tuy nhiên, thay vì dùng nó như một đặc trưng thay thế ảnh, TriHC-Net dùng nó như một tín hiệu bổ sung để điều biến biểu diễn thị giác. Đây là module chịu trách nhiệm đưa thông tin ngữ nghĩa phụ trợ vào nhánh ảnh trước khi mô hình tính các mục tiêu căn chỉnh, nhờ đó ảnh không chỉ được biểu diễn bởi đặc trưng thị giác thuần túy mà còn được đặt trong ngữ cảnh mô tả.

Module này nhận hai biểu diễn toàn cục trong cùng không gian embedding:

```text
v_g: image global feature
s_g: semantic-guide global feature
```

Sau đó, semantic guide được dùng như tín hiệu điều kiện để tạo biểu diễn ảnh đã được dẫn hướng:

```text
z_v = 0.7 * v_g + 0.3 * s_g
```

Tỷ lệ này giúp đặc trưng ảnh vẫn là thành phần chính, trong khi semantic guide đóng vai trò điều hướng. Nói cách khác, module không thay thế ảnh bằng mô tả phụ trợ, mà chỉ kéo biểu diễn ảnh về phía những thuộc tính có ý nghĩa ngữ nghĩa hơn. Cách kết hợp này đặc biệt hữu ích khi ảnh chứa nhiều chi tiết nhỏ nhưng mô tả truy vấn chỉ nhắc đến một phần thuộc tính.

Tương tự, ở nhánh tinh chỉnh, đặc trưng ảnh và đặc trưng semantic guide cũng được kết hợp để tạo biểu diễn refined:

```text
z_v_ref = 0.7 * v_ref + 0.3 * s_ref
```

Trong đó `v_ref` và `s_ref` là đặc trưng sau khối refinement.

Điểm quan trọng là module này được giữ tách biệt với cơ chế trọng số tin cậy của loss. Semantic Guidance Fusion thay đổi biểu diễn ảnh đầu vào của các mục tiêu căn chỉnh, còn Hybrid Evidence Weighting chỉ quyết định mỗi mẫu nên đóng góp bao nhiêu vào loss. Nhờ sự tách biệt này, mô hình có thể tận dụng semantic guide để làm giàu đặc trưng nhưng vẫn tránh để các tín hiệu phụ trợ thiếu nhất quán chi phối quá trình tối ưu.

## 6. Dual-Stream Context Refinement

TriHC-Net dùng một khối tinh chỉnh hai luồng để đưa ngữ cảnh văn bản vào ảnh và ngữ cảnh ảnh vào văn bản. Khối này nhận token-level features và attention maps từ bộ mã hóa nền, sau đó tạo ra:

```text
v_ref: visual refined feature
t_ref: textual refined feature
s_ref: semantic refined feature
```

Khối refinement có thể dùng adaptive gate để quyết định mức độ thông tin chéo được đưa vào từng luồng. Gate này thuộc về quá trình tinh chỉnh đặc trưng, không phải confidence gate của loss. Nói cách khác, TriHC-Net phân biệt rõ:

```text
context gate    : điều tiết feature refinement
evidence weight : điều tiết loss theo độ tin cậy mẫu
```

Sự phân tách này giúp mô hình vừa học được biểu diễn giàu ngữ cảnh, vừa tránh việc loss bị chi phối bởi các mẫu có tín hiệu phụ trợ kém tin cậy.

## 7. Global và Refined Alignment

TriHC-Net học hai loại căn chỉnh chính.

Thứ nhất là căn chỉnh toàn cục giữa biểu diễn ảnh có điều kiện và truy vấn:

```text
z_v <-> t_g
```

Thứ hai là căn chỉnh tinh chỉnh giữa biểu diễn refined của ảnh và văn bản:

```text
z_v_ref <-> t_ref
```

Hai loss này giúp mô hình đồng thời học quan hệ ảnh-văn bản ở mức tổng thể và mức ngữ cảnh đã tinh chỉnh. Với mỗi batch, các positive pairs được xác định theo định danh trong batch, còn negative pairs là các mẫu không khớp.

Tổng alignment loss cơ bản:

```text
L_align = L_global + L_refined
```

## 8. Hybrid Evidence Weighting

Thành phần quan trọng nhất của TriHC-Net là **Hybrid Evidence Weighting**, dùng để quyết định mẫu nào nên tin vào semantic guide nhiều hơn. Cơ chế này gồm hai nhánh confidence:

```text
global evidence confidence
triangular consistency confidence
```

### 8.1 Global Evidence Confidence

Đầu tiên, mô hình đo xem semantic guide có khớp với query và image ở mức toàn cục hay không:

```text
p_s2t: xác suất semantic guide khớp query đúng
p_s2v: xác suất semantic guide khớp image đúng
```

Confidence toàn cục được tính:

```text
alpha_global = sqrt(p_s2t * p_s2v)
```

Đây là tín hiệu ổn định vì nó dựa trên mức khớp toàn cục giữa các biểu diễn đã được huấn luyện trong cùng không gian embedding.

### 8.2 Triangular Consistency Confidence

Để kiểm tra consistency ở cấp token, trước hết chuẩn hóa đặc trưng:

```text
S = normalize(S)
T = normalize(T)
V = normalize(V)
```

Đường trực tiếp Semantic-Query:

```text
logits_st = S T^T / tau_token
P_st = masked_softmax(logits_st, query_mask)
```

Đường Semantic-Image:

```text
logits_sv = S V^T / tau_token
P_sv = masked_softmax(logits_sv, image_mask)
```

Đường Image-Query:

```text
logits_vt = V T^T / tau_token
P_vt = masked_softmax(logits_vt, query_mask)
```

Từ đó suy ra phân phối gián tiếp:

```text
P_indirect = P_sv P_vt
```

Trong đó `tau_token = 0.07`, tách biệt với temperature dùng cho ranking loss chính.

### 8.3 Bhattacharyya Triangular Overlap

Thay vì dùng divergence, TriHC-Net dùng độ chồng lấp Bhattacharyya giữa phân phối trực tiếp và gián tiếp:

```text
bc_n = sum_t sqrt(P_st[n,t] * P_indirect[n,t])
```

Với mỗi semantic token `n`, nếu hai đường correspondence đồng thuận, `bc_n` gần 1. Nếu hai đường không đồng thuận, `bc_n` giảm về gần 0.

Confidence tam giác cấp mẫu:

```text
alpha_tri = masked_mean_n(bc_n)
```

Sau đó:

```text
alpha_tri = detach(alpha_tri)
```

Việc tách gradient ngăn mô hình giảm loss bằng cách làm confidence sụp đổ. Confidence tam giác chỉ đóng vai trò đánh giá độ tin cậy, không phải một đường tối ưu trực tiếp.

## 9. Trọng Số Lai

Do `alpha_global` và `alpha_tri` có thang giá trị khác nhau, TriHC-Net chuẩn hóa chúng theo batch:

```text
w_global = alpha_global / sum(alpha_global)
w_tri    = alpha_tri    / sum(alpha_tri)
```

Sau đó tạo trọng số lai:

```text
w_hybrid = (1 - beta) * w_global + beta * w_tri
```

Với cấu hình mặc định:

```text
beta = 0.30
```

Nghĩa là 70% trọng số đến từ evidence toàn cục và 30% từ consistency tam giác. Thiết kế này giúp mô hình giữ được độ ổn định của tín hiệu toàn cục, đồng thời tận dụng khả năng phát hiện hallucination hoặc mismatch ở cấp token.

## 10. Hybrid Weighted Objective

Nhánh weighted objective dùng ba loss thành phần:

```text
L_s2t: semantic-guide to query loss
L_s2v: semantic-guide to image loss
L_t2v: query to image loss
```

Loss lai được tính:

```text
L_hybrid = mean_i [
    w_hybrid_i * (L_s2t_i + L_s2v_i)
    + (1 - w_hybrid_i) * L_t2v_i
]
```

Tổng loss huấn luyện:

```text
L_total = L_global + L_refined + L_hybrid
```

TriHC-Net không thêm consistency loss phụ, không dùng memory bank, không dùng identity prototype, không dùng learned reliability gate, không dùng optimal transport và không yêu cầu sampling đặc biệt. Điều này giữ kiến trúc gọn và dễ tích hợp vào pipeline truy hồi hiện có.

## 11. Chế Độ Huấn Luyện và Ablation

TriHC-Net hỗ trợ ba chế độ để phân tích đóng góp từng thành phần:

```text
global_only
triangular_jsd
hybrid_bc
```

`global_only` chỉ dùng confidence toàn cục, không tính token correspondence.

`triangular_jsd` dùng consistency dựa trên Jensen-Shannon để đối chiếu với phiên bản Bhattacharyya.

`hybrid_bc` là chế độ chính, dùng Bhattacharyya overlap và trọng số lai.

Trong suy luận, cả ba chế độ đều dùng cùng retrieval pipeline. Điều khác biệt chỉ nằm ở cách huấn luyện biểu diễn.

## 12. Thảo Luận

TriHC-Net được thiết kế theo ba nguyên tắc.

Thứ nhất, semantic guide không được xem là chân lý tuyệt đối. Nó phải được xác nhận bởi cả query và image patches.

Thứ hai, token-level consistency không nên thay thế hoàn toàn global confidence. Trong giai đoạn đầu huấn luyện, correspondence ở cấp token có thể chưa ổn định. Vì vậy, trọng số lai giúp cân bằng giữa tín hiệu toàn cục và bằng chứng tam giác.

Thứ ba, confidence tam giác cần được tách gradient. Nếu không, mô hình có thể học cách làm confidence giảm để giảm tác động của các loss khó, thay vì cải thiện biểu diễn ảnh-văn bản.

## 13. Kết Luận

Chúng tôi đề xuất TriHC-Net, một kiến trúc truy hồi người từ văn bản sang ảnh dựa trên căn chỉnh đa phương thức có hướng dẫn ngữ nghĩa và trọng số tin cậy lai. Phương pháp kết hợp evidence toàn cục với consistency tam giác cấp token, trong đó độ nhất quán được đo bằng Bhattacharyya overlap giữa đường Semantic-Query và đường Semantic-Image-Query. Cơ chế này giúp mô hình khai thác tín hiệu dẫn ngữ nghĩa một cách có kiểm soát, giảm ảnh hưởng của thông tin không được ảnh xác nhận, đồng thời giữ pipeline suy luận đơn giản.

Các thực nghiệm tiếp theo nên đánh giá TriHC-Net trên RSTPReid, CUHK-PEDES và ICFG-PEDES với các chỉ số R1, R5, R10, mAP và mINP, đồng thời so sánh các chế độ `global_only`, `triangular_jsd` và `hybrid_bc`.

## Tài Liệu Tham Khảo

[1] S. Li, T. Xiao, H. Li, B. Zhou, D. Yue, and X. Wang. Person Search With Natural Language Description. In CVPR, 2017.

[2] A. Radford, J. W. Kim, C. Hallacy, A. Ramesh, G. Goh, S. Agarwal, G. Sastry, A. Askell, P. Mishkin, J. Clark, G. Krueger, and I. Sutskever. Learning Transferable Visual Models From Natural Language Supervision. In ICML, 2021.

[3] D. Jiang and M. Ye. Cross-Modal Implicit Relation Reasoning and Aligning for Text-to-Image Person Retrieval. In CVPR, 2023.

[4] A. Zhu, Z. Wang, Y. Li, X. Wan, J. Jin, T. Wang, F. Hu, and G. Hua. DSSL: Deep Surroundings-person Separation Learning for Text-based Person Retrieval. In ACM MM, 2021.

## Phụ Lục A. Công Thức Rút Gọn

Global evidence confidence:

```text
alpha_global_i = sqrt(p_s2t_i * p_s2v_i)
```

Bhattacharyya token consistency:

```text
bc_i,n = sum_t sqrt(P_st_i,n,t * P_indirect_i,n,t)
```

Triangular sample confidence:

```text
alpha_tri_i = masked_mean_n(bc_i,n)
alpha_tri_i = detach(alpha_tri_i)
```

Hybrid weight:

```text
w_global = alpha_global / sum(alpha_global)
w_tri    = alpha_tri    / sum(alpha_tri)
w_hybrid = 0.7 * w_global + 0.3 * w_tri
```

Final objective:

```text
L_total = L_global + L_refined + mean_i[
    w_hybrid_i * (L_s2t_i + L_s2v_i)
    + (1 - w_hybrid_i) * L_t2v_i
]
```

## Phụ Lục B. Gợi Ý Tên Module

Để trình bày phương pháp như một kiến trúc độc lập, các module có thể được đặt tên như sau:

```text
Shared Vision-Language Encoder
Semantic Guidance Fusion
Dual-Stream Context Refinement
Hybrid Evidence Weighting
Bhattacharyya Triangular Overlap
Hybrid Weighted Objective
```

Các tên này mô tả đúng chức năng kỹ thuật nhưng không phụ thuộc vào tên gọi của bất kỳ kiến trúc hoặc paper trước đó.
