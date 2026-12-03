# TriHC-Net: Triangular Hybrid Consistency Network for Text-to-Image Person Retrieval

## Abstract

Text-to-image person retrieval aims to retrieve the target pedestrian image from a gallery using a natural-language description. The task is difficult because all candidates belong to the same semantic category, while the discriminative evidence often lies in fine-grained attributes such as clothing color, accessories, hairstyle, carried objects, pose, and body shape. This paper presents **TriHC-Net** (*Triangular Hybrid Consistency Network*), a vision-language retrieval architecture that combines semantic guidance, cross-modal refinement, and reliability-aware loss weighting.

TriHC-Net consists of three main components: **Semantic Guidance Fusion**, which injects auxiliary semantic guidance into visual representations; **Dual-Stream Context Refinement**, which refines image and text representations through cross-modal context; and **Hybrid Evidence Weighting**, which adjusts the contribution of each training sample using both global matching confidence and token-level triangular consistency. Instead of treating the auxiliary semantic guide as always reliable, TriHC-Net evaluates whether the guide is supported by both the query text and the image patches. The token-level reliability is measured by the Bhattacharyya overlap between a direct Semantic-Query correspondence path and an indirect Semantic-Image-Query path. This design reduces the influence of visually unsupported semantic cues while keeping the inference pipeline simple.

## 1. Introduction

Text-to-image person retrieval requires a model to rank pedestrian images according to their semantic compatibility with a textual query. Unlike generic image-text retrieval, this task demands very fine discrimination because gallery images usually describe people under similar scenes and categories. A single sentence may mention a red coat, dark trousers, a handbag, long hair, or a viewing direction; however, not every described attribute is clearly visible in the image. As a result, a retrieval model must learn not only cross-modal alignment but also the reliability of the alignment evidence.

Modern vision-language models provide strong shared embedding spaces for aligning images and text. Nevertheless, person retrieval remains challenging because the relevant attributes are often local and ambiguous. A natural strategy is to introduce an auxiliary semantic guide that summarizes the pedestrian appearance. Such guidance can help bridge the semantic gap between the image and the query, but it can also introduce noise if some guided details are not visually grounded.

TriHC-Net addresses this issue by evaluating the semantic guide through a triangular relation:

```text
Semantic guide <-> Query tokens
Semantic guide <-> Image patches <-> Query tokens
```

If a semantic-guide token matches the query and is also supported by an image-mediated correspondence path, it should be considered reliable. If it matches the query but lacks image support, its contribution to the training objective should be reduced. In this way, TriHC-Net uses semantic guidance without allowing unsupported signals to dominate optimization.

## 2. Related Work

### 2.1 Text-Based Person Retrieval

Text-based person retrieval was formally introduced with the CUHK-PEDES benchmark by Li et al. [1], where pedestrian images are searched using natural-language descriptions. Early methods usually learn a shared embedding space through dual encoders and global image-text matching objectives. These approaches establish the basic retrieval paradigm, but they struggle when the query contains fine-grained local attributes or when visually similar identities differ only in small details.

Subsequent datasets and benchmarks, including RSTPReid introduced with DSSL [4] and ICFG-PEDES used in fine-grained text-based person search studies [5], further emphasize real-world challenges such as illumination variation, camera viewpoint changes, background clutter, and identity-centric descriptions. These benchmarks make it clear that sentence-level matching alone is insufficient for robust person retrieval.

### 2.2 Vision-Language Pretraining

Large-scale vision-language pretraining has become an important foundation for cross-modal retrieval. CLIP [2] learns transferable image and text representations from large-scale image-caption pairs and provides a strong initialization for downstream retrieval tasks. However, a general pretraining objective does not directly solve the person retrieval problem, where the key evidence is often local, subtle, and identity-specific.

Therefore, many recent methods adapt pretrained vision-language encoders with task-specific alignment objectives. Instead of only aligning global image and sentence embeddings, these methods exploit patch-token interactions, distribution matching, or refined local cues. TriHC-Net follows this direction but focuses on a different question: how to measure whether an auxiliary semantic cue is trustworthy for a particular image-query pair.

### 2.3 Fine-Grained Cross-Modal Alignment

Fine-grained alignment methods aim to connect local visual regions with textual tokens or phrases. IRRA [3] reasons over implicit relations between local visual and textual tokens and improves global matching without requiring additional part supervision. DSSL [4] separates person information from surrounding context and shows that background distraction can hurt text-based person retrieval. Semantic-aligned representation learning [5] further highlights the importance of aligning textual semantics with discriminative pedestrian features.

These works demonstrate that local interaction is essential, but they usually focus on improving representation matching itself. TriHC-Net instead uses token-level correspondence as a reliability signal for loss weighting. The proposed triangular consistency check asks whether a semantic-guide token has a coherent direct path to the query and an indirect path through image patches. This makes the weighting mechanism more sensitive to visually grounded evidence.

### 2.4 Reliability-Aware Training

Real-world text-image pairs may contain incomplete descriptions, ambiguous attributes, or weak visual evidence. Recent work has explored different forms of robust alignment, including noisy-pair handling, semantic enhancement, and fine-grained matching. However, many strategies require additional generated data, inference-time refinement, identity prototypes, or extra memory structures.

TriHC-Net avoids these requirements. It computes reliability only from the current paired sample, using already available token features. This preserves the original retrieval pipeline at inference time while adding a training-time mechanism that down-weights unreliable semantic evidence. The proposed Hybrid Evidence Weighting combines stable global confidence with triangular token consistency, balancing robustness and optimization stability.

## 3. Method Overview

TriHC-Net receives three inputs during training:

```text
I: pedestrian image
Q: text query
G: auxiliary semantic guide
```

The architecture contains four processing blocks:

1. **Shared Vision-Language Encoder** encodes the image, query, and semantic guide into a shared embedding space.
2. **Semantic Guidance Fusion** conditions the visual representation on the semantic guide before alignment losses are computed.
3. **Dual-Stream Context Refinement** refines image and text representations through cross-modal contextual interaction.
4. **Hybrid Evidence Weighting** computes reliability-aware sample weights from global confidence and token-level triangular consistency.

The training pipeline can be summarized as:

```text
I, Q, G
  -> shared encoder
  -> global representations
  -> refined representations
  -> global alignment loss + refined alignment loss
  -> hybrid evidence weighting loss
```

During inference, only image and query embeddings are needed. The model ranks gallery images by cosine similarity, and the triangular consistency branch is not used.

## 4. Input Representations

After the shared encoder, TriHC-Net obtains:

```text
V in R[B, Nv, D]: image token features
T in R[B, Nt, D]: query token features
S in R[B, Ns, D]: semantic-guide token features
```

where:

```text
B  : batch size
Nv : number of image tokens
Nt : number of query tokens
Ns : number of semantic-guide tokens
D  : shared embedding dimension
```

Global representations are extracted from representative tokens:

```text
v_g: image global feature
t_g: query global feature
s_g: semantic-guide global feature
```

Special tokens are excluded from token-level consistency:

```text
text mask  : remove padding, BOS, and EOS tokens
image mask : remove the CLS token and keep patch tokens
```

This masking ensures that triangular consistency is computed over content-bearing tokens rather than global or padding tokens.

## 5. Semantic Guidance Fusion

The auxiliary semantic guide provides a compact description of the pedestrian. TriHC-Net does not use this guide as a replacement for the image feature. Instead, it uses the guide as a conditioning signal that enriches the visual representation.

Given the image global feature `v_g` and the semantic-guide global feature `s_g`, the conditioned visual representation is:

```text
z_v = 0.7 * v_g + 0.3 * s_g
```

This formulation keeps the image feature dominant while allowing semantic guidance to shift the representation toward meaningful attributes. The same idea is applied to refined features:

```text
z_v_ref = 0.7 * v_ref + 0.3 * s_ref
```

where `v_ref` and `s_ref` are the refined visual and semantic-guide representations. Importantly, Semantic Guidance Fusion is separate from the loss weighting mechanism. It modifies the representation used for alignment, while Hybrid Evidence Weighting controls how much each training sample contributes to the objective.

## 6. Dual-Stream Context Refinement

TriHC-Net uses a dual-stream refinement block to incorporate cross-modal context into visual and textual features. The block receives token-level features and attention maps from the shared encoder and produces:

```text
v_ref: visual refined feature
t_ref: textual refined feature
s_ref: semantic-guide refined feature
```

The refinement block may use an adaptive context gate to control how much cross-modal information is injected into each stream. This gate belongs to feature refinement, not to the reliability weighting of the loss. The distinction is:

```text
context gate    : controls feature refinement
evidence weight : controls sample contribution in the loss
```

This separation allows the model to learn context-rich representations while avoiding over-reliance on unreliable semantic evidence.

## 7. Global and Refined Alignment

TriHC-Net optimizes two alignment objectives.

The first objective aligns the conditioned visual representation with the query global representation:

```text
z_v <-> t_g
```

The second objective aligns refined visual and textual representations:

```text
z_v_ref <-> t_ref
```

These two losses are kept unchanged in the main architecture. Hybrid Evidence Weighting only affects the reliability-aware auxiliary alignment loss described below.

## 8. Hybrid Evidence Weighting

Hybrid Evidence Weighting computes a sample-level reliability score from two sources:

1. global evidence confidence;
2. triangular token consistency.

The global confidence is stable early in training because it uses sample-level matching probabilities. Token consistency is more fine-grained because it compares direct and image-mediated token correspondence paths. TriHC-Net combines them to obtain a reliable training weight.

### 8.1 Global Evidence Confidence

Let `p_s2t_i` denote the probability that the semantic guide of sample `i` matches the correct query, and let `p_s2v_i` denote the probability that the semantic guide matches the correct image. The global confidence is:

```text
alpha_global_i = sqrt(p_s2t_i * p_s2v_i)
```

This confidence captures whether the semantic guide is globally compatible with both modalities.

### 8.2 Triangular Token Consistency

Token features are L2-normalized:

```text
S = normalize(S)
T = normalize(T)
V = normalize(V)
```

The direct Semantic-Query path is:

```text
logits_st = S T^T / tau_token
P_st = masked_softmax(logits_st, query_mask)
```

The Semantic-Image path is:

```text
logits_sv = S V^T / tau_token
P_sv = masked_softmax(logits_sv, image_mask)
```

The Image-Query path is:

```text
logits_vt = V T^T / tau_token
P_vt = masked_softmax(logits_vt, query_mask)
```

The indirect Semantic-Image-Query correspondence is:

```text
P_indirect = P_sv P_vt
P_indirect = P_indirect / clamp(sum_t(P_indirect), min=eps)
```

The resulting shapes are:

```text
P_st       : [B, Ns, Nt]
P_sv       : [B, Ns, Nv]
P_vt       : [B, Nv, Nt]
P_indirect : [B, Ns, Nt]
```

### 8.3 Bhattacharyya Triangular Overlap

For each valid semantic-guide token, TriHC-Net compares `P_st` and `P_indirect` using Bhattacharyya overlap:

```text
bc_i,n = sum_t sqrt(P_st_i,n,t * P_indirect_i,n,t)
```

The token confidence is:

```text
token_confidence_i,n = clamp(bc_i,n, min=0, max=1)
```

The triangular sample confidence is the masked mean over valid semantic-guide tokens:

```text
alpha_tri_i =
    sum_n summary_mask_i,n * token_confidence_i,n
    / clamp(sum_n summary_mask_i,n, min=1)
```

In the default hybrid mode, `alpha_tri` is detached before it is used as a loss weight. This prevents the model from reducing the weight itself instead of improving the underlying representation.

## 9. Hybrid Sample Weight

The two confidence values are normalized inside the batch:

```text
w_global_i = alpha_global_i / sum_j(alpha_global_j)
w_tri_i    = alpha_tri_i    / sum_j(alpha_tri_j)
```

The final hybrid weight is:

```text
w_hybrid_i = 0.7 * w_global_i + 0.3 * w_tri_i
```

This design keeps the stable behavior of global confidence while injecting visually grounded token-level evidence. No memory bank, identity prototype, optimal transport, learned reliability gate, or inference-time re-ranking is introduced.

## 10. Hybrid Weighted Objective

TriHC-Net keeps the three per-sample auxiliary losses:

```text
L_s2t_i: semantic guide to query loss
L_s2v_i: semantic guide to image loss
L_t2v_i: query to image loss
```

The hybrid weighted objective is:

```text
L_hybrid =
    mean_i [
        w_hybrid_i * (L_s2t_i + L_s2v_i)
        + (1 - w_hybrid_i) * L_t2v_i
    ]
```

The total training objective is:

```text
L_total = L_global + L_refined + L_hybrid
```

The global alignment loss, refined alignment loss, and retrieval scoring function are not modified.

## 11. Training Modes and Ablation

TriHC-Net supports three confidence modes for analysis:

```text
global_only
triangular_jsd
hybrid_bc
```

`global_only` uses only sample-level global confidence and does not compute token correspondence. `triangular_jsd` compares direct and indirect distributions with Jensen-Shannon divergence. `hybrid_bc` is the default mode and uses Bhattacharyya overlap with hybrid weighting.

All modes use the same retrieval pipeline during inference. They differ only in how the training loss is weighted.

## 12. Discussion

TriHC-Net follows three design principles.

First, the semantic guide is treated as useful but not always correct. It should be supported by both the query and image patches before it receives high token-level confidence.

Second, token-level consistency should not fully replace global confidence. Early in training, token correspondence can be noisy, so a hybrid weight provides a more stable optimization signal.

Third, the default triangular confidence is detached when used as a reliability weight. Without detachment, the model could reduce confidence to lower the impact of hard losses rather than improving image-text representations.

## 13. Conclusion

This paper presents TriHC-Net, a text-to-image person retrieval architecture based on semantic guidance and triangular reliability weighting. The method combines global evidence confidence with token-level Bhattacharyya triangular overlap between the direct Semantic-Query path and the indirect Semantic-Image-Query path. This mechanism allows the model to exploit auxiliary semantic guidance while reducing the influence of visually unsupported cues.

TriHC-Net keeps inference simple: no additional memory bank, identity prototype, optimal transport, learned reliability gate, or inference-time re-ranking is required. Future experiments should evaluate the method on CUHK-PEDES, ICFG-PEDES, and RSTPReid using Rank-1, Rank-5, Rank-10, mAP, and mINP, and should compare `global_only`, `triangular_jsd`, and `hybrid_bc` ablations.

## References

[1] S. Li, T. Xiao, H. Li, B. Zhou, D. Yue, and X. Wang. Person Search With Natural Language Description. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, pages 1970-1979, 2017.

[2] A. Radford, J. W. Kim, C. Hallacy, A. Ramesh, G. Goh, S. Agarwal, G. Sastry, A. Askell, P. Mishkin, J. Clark, G. Krueger, and I. Sutskever. Learning Transferable Visual Models From Natural Language Supervision. In Proceedings of the 38th International Conference on Machine Learning, volume 139 of Proceedings of Machine Learning Research, pages 8748-8763, 2021.

[3] D. Jiang and M. Ye. Cross-Modal Implicit Relation Reasoning and Aligning for Text-to-Image Person Retrieval. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 2787-2797, 2023.

[4] A. Zhu, Z. Wang, Y. Li, X. Wan, J. Jin, T. Wang, F. Hu, and G. Hua. DSSL: Deep Surroundings-person Separation Learning for Text-based Person Retrieval. In Proceedings of the 29th ACM International Conference on Multimedia, pages 209-217, 2021.

[5] S. Li, M. Cao, and M. Zhang. Learning Semantic-Aligned Feature Representation for Text-Based Person Search. In Proceedings of the IEEE International Conference on Acoustics, Speech and Signal Processing, pages 2724-2728, 2022.

[6] Q. Wang, X. Ma, X. Jiang, J. Ji, and H. Pan. Towards Unified Bijective Image-Text Generation for Text-to-Image Person Re-Identification. Knowledge-Based Systems, 2025.

[7] S. Xie, C. Zhang, E. Ning, Z. Li, Z. Wang, and C. Wei. Full-view Salient Feature Mining and Alignment for Text-Based Person Search. Expert Systems with Applications, 251:124071, 2024.

[8] F. Chen, J. He, Y. Liu, and X. Qu. Text-based Person Search via Fine-grained Cross-modal Semantic Alignment. Signal Processing: Image Communication, 142:117478, 2026.

## Appendix A. Compact Formulation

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

## Appendix B. Suggested Module Names

To present the method as an independent architecture, the modules can be named:

```text
Shared Vision-Language Encoder
Semantic Guidance Fusion
Dual-Stream Context Refinement
Hybrid Evidence Weighting
Bhattacharyya Triangular Overlap
Hybrid Weighted Objective
```

These names describe the technical function of each component without depending on any previous architecture-specific terminology.
