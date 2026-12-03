# Proposal: TriHC-Net - Triangular Hybrid Consistency Network for Text-to-Image Person Retrieval

## Phần A. Bản Tiếng Việt

### 1. Tên Đề Xuất

**TriHC-Net: Mạng Nhất Quán Tam Giác Lai Cho Truy Hồi Người Từ Văn Bản Sang Ảnh**

Tên tiếng Anh đầy đủ: **Triangular Hybrid Consistency Network for Text-to-Image Person Retrieval**.

### 2. Bối Cảnh Và Động Lực

Truy hồi người từ văn bản sang ảnh là bài toán tìm kiếm ảnh người phù hợp nhất với một mô tả ngôn ngữ tự nhiên. Khác với truy hồi ảnh-văn bản tổng quát, bài toán này khó hơn vì mọi ảnh ứng viên đều thuộc cùng một lớp đối tượng là người. Do đó, mô hình phải phân biệt các chi tiết nhỏ như màu áo, kiểu quần, túi xách, tóc, giày dép, dáng đứng, hoặc hướng nhìn.

Các mô hình ảnh-văn bản hiện đại thường học một không gian embedding chung cho ảnh và câu truy vấn. Cách tiếp cận này hiệu quả ở mức toàn cục, nhưng vẫn gặp hạn chế khi mô tả chứa nhiều thuộc tính cục bộ, khi ảnh bị che khuất, hoặc khi một số chi tiết trong mô tả không được thể hiện rõ trong ảnh. Một hướng cải thiện là bổ sung một đoạn dẫn ngữ nghĩa phụ trợ để cung cấp mô tả cô đọng hơn về đối tượng. Tuy nhiên, đoạn dẫn này không nên được xem là hoàn toàn đáng tin cậy, vì nó có thể chứa tín hiệu phù hợp với truy vấn nhưng không được ảnh xác nhận.

TriHC-Net được đề xuất để giải quyết vấn đề đó bằng cách đánh giá độ tin cậy của tín hiệu dẫn ngữ nghĩa thông qua một quan hệ tam giác giữa semantic guide, query tokens và image patches.

### 3. Vấn Đề Nghiên Cứu

Vấn đề chính của đề xuất là:

```text
Làm thế nào để tận dụng semantic guide trong huấn luyện truy hồi người,
nhưng không để các tín hiệu thiếu căn cứ thị giác làm lệch quá trình tối ưu?
```

Cụ thể, proposal tập trung vào ba câu hỏi:

1. Semantic guide có thực sự phù hợp với query hay không?
2. Semantic guide có được các patch ảnh xác nhận hay không?
3. Nếu semantic guide chỉ phù hợp với query nhưng không được ảnh xác nhận, mô hình nên giảm ảnh hưởng của mẫu đó trong loss như thế nào?

### 4. Ý Tưởng Chính

TriHC-Net kiểm tra độ nhất quán của semantic guide qua hai đường tương ứng:

```text
Direct path:
Semantic guide <-> Query tokens

Indirect path:
Semantic guide <-> Image patches <-> Query tokens
```

Nếu hai đường này cho phân phối tương ứng gần nhau, semantic guide được xem là đáng tin cậy. Nếu hai đường khác nhau mạnh, semantic guide có thể đang chứa thông tin không được ảnh hỗ trợ, và mẫu huấn luyện đó cần được giảm trọng số.

Điểm quan trọng của proposal là không thay đổi pipeline suy luận. Cơ chế tam giác chỉ được dùng trong huấn luyện để điều chỉnh trọng số loss.

### 5. Kiến Trúc Đề Xuất

TriHC-Net gồm bốn thành phần chính:

1. **Shared Vision-Language Encoder**  
   Mã hóa ảnh, query và semantic guide vào cùng không gian embedding.

2. **Semantic Guidance Fusion**  
   Dùng semantic guide để điều biến biểu diễn ảnh. Module này không thay thế ảnh bằng semantic guide, mà chỉ làm giàu biểu diễn ảnh bằng tín hiệu ngữ nghĩa.

3. **Dual-Stream Context Refinement**  
   Tinh chỉnh biểu diễn ảnh và văn bản thông qua tương tác ngữ cảnh chéo, giúp mô hình học các quan hệ cục bộ giữa token và patch.

4. **Hybrid Evidence Weighting**  
   Tạo trọng số tin cậy cho từng mẫu huấn luyện bằng cách kết hợp confidence toàn cục với consistency tam giác ở cấp token.

### 6. Công Thức Phương Pháp

Sau encoder, ta có:

```text
S in R[B, Ns, D]: semantic-guide token features
T in R[B, Nt, D]: query token features
V in R[B, Nv, D]: image patch features
```

Các đặc trưng được chuẩn hóa:

```text
S = normalize(S)
T = normalize(T)
V = normalize(V)
```

Đường trực tiếp Semantic-Query:

```text
P_st = softmax(S T^T / tau_token)
```

Đường gián tiếp Semantic-Image-Query:

```text
P_sv = softmax(S V^T / tau_token)
P_vt = softmax(V T^T / tau_token)
P_indirect = P_sv P_vt
```

Độ nhất quán token được đo bằng Bhattacharyya overlap:

```text
bc_i,n = sum_t sqrt(P_st_i,n,t * P_indirect_i,n,t)
```

Confidence tam giác của sample:

```text
alpha_tri_i = masked_mean_n(bc_i,n)
```

Confidence toàn cục:

```text
alpha_global_i = sqrt(p_s2t_i * p_s2v_i)
```

Trọng số lai:

```text
w_global_i = alpha_global_i / sum_j(alpha_global_j)
w_tri_i    = alpha_tri_i    / sum_j(alpha_tri_j)
w_hybrid_i = 0.7 * w_global_i + 0.3 * w_tri_i
```

Loss cuối:

```text
L_total = L_global + L_refined + L_hybrid
```

Trong đó:

```text
L_hybrid = mean_i [
    w_hybrid_i * (L_s2t_i + L_s2v_i)
    + (1 - w_hybrid_i) * L_t2v_i
]
```

### 7. Đóng Góp Dự Kiến

Proposal này kỳ vọng có ba đóng góp chính:

1. Đề xuất cơ chế **triangular consistency** để đánh giá semantic guide thông qua cả query và image patches.
2. Đề xuất **Hybrid Evidence Weighting**, kết hợp confidence toàn cục ổn định với token-level consistency giàu thông tin.
3. Giữ pipeline suy luận đơn giản, không yêu cầu memory bank, prototype danh tính, optimal transport, learned reliability gate hoặc re-ranking ở inference.

### 8. Kế Hoạch Thực Nghiệm

Các bộ dữ liệu dự kiến:

```text
CUHK-PEDES
ICFG-PEDES
RSTPReid
```

Các chỉ số đánh giá:

```text
Rank-1
Rank-5
Rank-10
mAP
mINP
```

Các cấu hình ablation:

```text
global_only
triangular_jsd
hybrid_bc
```

Các câu hỏi thực nghiệm chính:

1. TriHC-Net có cải thiện Rank-1 và mAP so với confidence toàn cục không?
2. Bhattacharyya overlap có ổn định hơn Jensen-Shannon divergence trong token-level consistency không?
3. Hybrid weighting có tránh được hiện tượng confidence collapse không?
4. Cơ chế tam giác có tăng chi phí huấn luyện đáng kể không?
5. Inference có giữ nguyên tốc độ và pipeline không?

### 9. Rủi Ro Và Cách Xử Lý

Rủi ro thứ nhất là token-level correspondence có thể quá nhiễu ở giai đoạn đầu huấn luyện. Cách xử lý là dùng hybrid weighting để giữ confidence toàn cục làm tín hiệu ổn định.

Rủi ro thứ hai là confidence tam giác có thể bị collapse quá thấp hoặc quá cao. Cách xử lý là theo dõi `alpha_tri_mean`, `alpha_tri_std`, `token_confidence_mean`, `token_confidence_std` và so sánh với global confidence.

Rủi ro thứ ba là semantic guide có thể không nhất quán với ảnh. Đây chính là trường hợp proposal muốn xử lý: nếu semantic guide không được ảnh xác nhận, trọng số của nó sẽ giảm.

### 10. Kết Quả Kỳ Vọng

TriHC-Net được kỳ vọng cải thiện độ chính xác truy hồi bằng cách giảm ảnh hưởng của các tín hiệu phụ trợ thiếu căn cứ thị giác. Mô hình vẫn giữ inference đơn giản, vì tất cả computation tam giác chỉ diễn ra trong huấn luyện. Nếu thành công, phương pháp sẽ cung cấp một cách dùng semantic guide có kiểm soát hơn cho text-to-image person retrieval.

## Part B. English Version

### 1. Proposed Title

**TriHC-Net: Triangular Hybrid Consistency Network for Text-to-Image Person Retrieval**

### 2. Background and Motivation

Text-to-image person retrieval aims to find the pedestrian image that best matches a natural-language query. Compared with generic image-text retrieval, this task is more challenging because all gallery candidates belong to the same semantic category: pedestrian. Therefore, the model must distinguish fine-grained attributes such as clothing color, trousers, bags, hairstyle, shoes, pose, and viewing direction.

Modern vision-language models usually learn a shared embedding space for images and text. While this strategy is effective for global alignment, it remains limited when queries contain local attributes, when visual evidence is occluded, or when some textual details are not clearly visible in the image. A useful strategy is to introduce an auxiliary semantic guide that summarizes the pedestrian appearance. However, this guide should not be treated as always reliable, because it may contain cues that match the query but are not supported by the image.

TriHC-Net is proposed to address this issue by evaluating semantic guidance through a triangular relation among semantic-guide tokens, query tokens, and image patches.

### 3. Research Problem

The core research problem is:

```text
How can we exploit semantic guidance for text-to-image person retrieval
without allowing visually unsupported cues to distort training?
```

The proposal focuses on three questions:

1. Is the semantic guide compatible with the query?
2. Is the semantic guide supported by image patches?
3. If the semantic guide matches the query but lacks image support, how should its contribution to the loss be reduced?

### 4. Main Idea

TriHC-Net checks the consistency of semantic guidance through two correspondence paths:

```text
Direct path:
Semantic guide <-> Query tokens

Indirect path:
Semantic guide <-> Image patches <-> Query tokens
```

If the two paths produce similar correspondence distributions, the semantic guide is considered reliable. If they disagree, the guide may contain visually unsupported information, and the corresponding training sample should receive a lower reliability weight.

The key design principle is that the triangular mechanism is used only during training. The inference pipeline remains unchanged.

### 5. Proposed Architecture

TriHC-Net consists of four main components:

1. **Shared Vision-Language Encoder**  
   Encodes the image, query, and semantic guide into a shared embedding space.

2. **Semantic Guidance Fusion**  
   Conditions the visual representation on the semantic guide. The guide does not replace the image feature; it enriches the visual representation with auxiliary semantic information.

3. **Dual-Stream Context Refinement**  
   Refines image and text representations through cross-modal context interaction, allowing the model to capture local token-patch relations.

4. **Hybrid Evidence Weighting**  
   Computes sample-level reliability weights by combining global confidence with token-level triangular consistency.

### 6. Method Formulation

After the encoder, the model obtains:

```text
S in R[B, Ns, D]: semantic-guide token features
T in R[B, Nt, D]: query token features
V in R[B, Nv, D]: image patch features
```

The features are normalized:

```text
S = normalize(S)
T = normalize(T)
V = normalize(V)
```

Direct Semantic-Query path:

```text
P_st = softmax(S T^T / tau_token)
```

Indirect Semantic-Image-Query path:

```text
P_sv = softmax(S V^T / tau_token)
P_vt = softmax(V T^T / tau_token)
P_indirect = P_sv P_vt
```

Token-level consistency is measured using Bhattacharyya overlap:

```text
bc_i,n = sum_t sqrt(P_st_i,n,t * P_indirect_i,n,t)
```

Triangular sample confidence:

```text
alpha_tri_i = masked_mean_n(bc_i,n)
```

Global confidence:

```text
alpha_global_i = sqrt(p_s2t_i * p_s2v_i)
```

Hybrid weight:

```text
w_global_i = alpha_global_i / sum_j(alpha_global_j)
w_tri_i    = alpha_tri_i    / sum_j(alpha_tri_j)
w_hybrid_i = 0.7 * w_global_i + 0.3 * w_tri_i
```

Final objective:

```text
L_total = L_global + L_refined + L_hybrid
```

where:

```text
L_hybrid = mean_i [
    w_hybrid_i * (L_s2t_i + L_s2v_i)
    + (1 - w_hybrid_i) * L_t2v_i
]
```

### 7. Expected Contributions

This proposal aims to make three contributions:

1. A **triangular consistency** mechanism that evaluates semantic guidance through both query tokens and image patches.
2. A **Hybrid Evidence Weighting** strategy that combines stable global confidence with informative token-level consistency.
3. A simple inference pipeline that requires no memory bank, identity prototype, optimal transport, learned reliability gate, or inference-time re-ranking.

### 8. Experimental Plan

Target datasets:

```text
CUHK-PEDES
ICFG-PEDES
RSTPReid
```

Evaluation metrics:

```text
Rank-1
Rank-5
Rank-10
mAP
mINP
```

Ablation settings:

```text
global_only
triangular_jsd
hybrid_bc
```

Main experimental questions:

1. Does TriHC-Net improve Rank-1 and mAP compared with global confidence weighting?
2. Is Bhattacharyya overlap more stable than Jensen-Shannon divergence for token-level consistency?
3. Does hybrid weighting prevent confidence collapse?
4. Does triangular consistency introduce acceptable training overhead?
5. Does the inference speed and pipeline remain unchanged?

### 9. Risks and Mitigation

The first risk is that token-level correspondence may be noisy early in training. This is mitigated by hybrid weighting, where global confidence remains the stable component.

The second risk is confidence collapse, where triangular confidence becomes too low or too high. This can be monitored using `alpha_tri_mean`, `alpha_tri_std`, `token_confidence_mean`, and `token_confidence_std`.

The third risk is semantic-guide inconsistency. This is exactly the case that TriHC-Net is designed to handle: if the semantic guide is not supported by image evidence, its weight is reduced.

### 10. Expected Outcome

TriHC-Net is expected to improve retrieval performance by reducing the influence of visually unsupported auxiliary semantic cues. The method keeps inference simple because triangular consistency is computed only during training. If successful, the proposal will provide a controlled and reliability-aware way to use semantic guidance in text-to-image person retrieval.

## References / Tài Liệu Tham Khảo

[1] S. Li, T. Xiao, H. Li, B. Zhou, D. Yue, and X. Wang. Person Search With Natural Language Description. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, pages 1970-1979, 2017.

[2] A. Radford, J. W. Kim, C. Hallacy, A. Ramesh, G. Goh, S. Agarwal, G. Sastry, A. Askell, P. Mishkin, J. Clark, G. Krueger, and I. Sutskever. Learning Transferable Visual Models From Natural Language Supervision. In Proceedings of the 38th International Conference on Machine Learning, volume 139 of Proceedings of Machine Learning Research, pages 8748-8763, 2021.

[3] D. Jiang and M. Ye. Cross-Modal Implicit Relation Reasoning and Aligning for Text-to-Image Person Retrieval. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 2787-2797, 2023.

[4] A. Zhu, Z. Wang, Y. Li, X. Wan, J. Jin, T. Wang, F. Hu, and G. Hua. DSSL: Deep Surroundings-person Separation Learning for Text-based Person Retrieval. In Proceedings of the 29th ACM International Conference on Multimedia, pages 209-217, 2021.

[5] S. Li, M. Cao, and M. Zhang. Learning Semantic-Aligned Feature Representation for Text-Based Person Search. In Proceedings of the IEEE International Conference on Acoustics, Speech and Signal Processing, pages 2724-2728, 2022.

[6] S. Xie, C. Zhang, E. Ning, Z. Li, Z. Wang, and C. Wei. Full-view Salient Feature Mining and Alignment for Text-Based Person Search. Expert Systems with Applications, 251:124071, 2024.
