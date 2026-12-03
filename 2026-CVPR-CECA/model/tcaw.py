import math

from typing import Dict



import torch
import torch.nn.functional as F


TCAW_LOGIT_CLAMP = 30.0
TCAW_FEATURE_CLAMP = 1.0e4


def _finite_clamp(
    values: torch.Tensor,
    clamp_value: float,
    nan: float = 0.0,
    posinf: float = None,
    neginf: float = None,
) -> torch.Tensor:
    pos = clamp_value if posinf is None else posinf
    neg = -clamp_value if neginf is None else neginf
    values = torch.nan_to_num(values.float(), nan=nan, posinf=pos, neginf=neg)
    return values.clamp(min=-clamp_value, max=clamp_value)


def _as_bool_mask(mask: torch.Tensor, name: str) -> torch.Tensor:
    if not torch.is_tensor(mask):
        raise TypeError(f"{name} must be a torch.Tensor.")
    return mask.to(dtype=torch.bool)





def _broadcast_mask(mask: torch.Tensor, logits: torch.Tensor, dim: int) -> torch.Tensor:

    dim = dim % logits.dim()

    mask = mask.to(device=logits.device, dtype=torch.bool)

    if mask.shape == logits.shape:

        return mask



    if mask.dim() == 1 and mask.size(0) == logits.size(dim):

        view_shape = [1] * logits.dim()

        view_shape[dim] = mask.size(0)

        return mask.view(view_shape).expand_as(logits)



    if (

        mask.dim() == 2

        and logits.dim() >= 2

        and mask.size(0) == logits.size(0)

        and mask.size(1) == logits.size(dim)

    ):

        view_shape = [1] * logits.dim()

        view_shape[0] = mask.size(0)

        view_shape[dim] = mask.size(1)

        return mask.view(view_shape).expand_as(logits)



    try:

        return torch.broadcast_to(mask, logits.shape)

    except RuntimeError as exc:

        raise ValueError(

            f"mask shape {tuple(mask.shape)} cannot broadcast to logits "

            f"shape {tuple(logits.shape)} along dim {dim}."

        ) from exc





def masked_softmax(
    logits: torch.Tensor,
    mask: torch.Tensor,
    dim: int,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Apply a numerically safe masked softmax.



    Args:

        logits: Similarity tensor of any shape.

        mask: Boolean-like tensor broadcastable to logits; valid entries are True.

        dim: Softmax dimension.
        eps: Clamp value used when re-normalizing valid probabilities.

    Returns:
        A probability tensor with the same shape as logits. Invalid
        positions are exactly zero and valid positions sum to one along dim.


    Raises:

        ValueError: If any row along dim has no valid entries.

    """

    if logits.numel() == 0:

        raise ValueError("masked_softmax received an empty logits tensor.")



    dim = dim % logits.dim()

    mask = _broadcast_mask(_as_bool_mask(mask, "mask"), logits, dim)

    valid_counts = mask.sum(dim=dim, keepdim=True)

    if torch.any(valid_counts == 0):

        bad = int((valid_counts == 0).sum().detach().cpu().item())

        raise ValueError(

            f"masked_softmax received {bad} all-masked row(s) along dim {dim}."

        )



    logits_f = _finite_clamp(logits, TCAW_LOGIT_CLAMP)
    mask_value = torch.finfo(logits_f.dtype).min
    masked_logits = logits_f.masked_fill(~mask, mask_value)
    probs = F.softmax(masked_logits, dim=dim) * mask.to(dtype=logits_f.dtype)
    probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
    normalizer = probs.sum(dim=dim, keepdim=True).clamp_min(eps)
    return (probs / normalizer).to(dtype=logits.dtype)




def build_text_content_mask(token_ids: torch.Tensor) -> torch.Tensor:

    """Build a content-token mask for CLIP text ids.



    Args:

        token_ids: Token ids with shape [B, N].



    Returns:

        Boolean content mask with shape [B, N]. Padding id 0, BOS at index 0,

        and EOS at token_ids.argmax(dim=-1) are excluded.

    """

    if token_ids.dim() != 2:

        raise ValueError(f"token_ids must have shape [B, N], got {tuple(token_ids.shape)}.")



    batch_size, seq_len = token_ids.shape

    if seq_len < 2:

        raise ValueError("text sequence must contain at least BOS and EOS positions.")



    mask = token_ids.ne(0)

    mask[:, 0] = False

    eos_idx = token_ids.argmax(dim=-1)

    mask[torch.arange(batch_size, device=token_ids.device), eos_idx] = False

    if torch.any(mask.sum(dim=-1) == 0):

        bad = torch.nonzero(mask.sum(dim=-1) == 0, as_tuple=False).flatten()

        bad_list = bad[:8].detach().cpu().tolist()

        raise ValueError(

            "No valid content tokens after removing padding/BOS/EOS for "

            f"sample indices {bad_list}."

        )

    return mask





def build_image_patch_mask(image_tokens: torch.Tensor) -> torch.Tensor:

    """Build an image-patch mask for ViT tokens.



    Args:

        image_tokens: Image token features with shape [B, Nv, D].



    Returns:

        Boolean patch mask with shape [B, Nv]. The CLS token at index 0 is

        excluded and all remaining patch tokens are valid.

    """

    if image_tokens.dim() != 3:

        raise ValueError(

            "image_tokens must have shape [B, Nv, D]; TCAW requires patch tokens."

        )

    batch_size, num_tokens, _ = image_tokens.shape

    if num_tokens <= 1:

        raise ValueError("image_tokens must include at least one non-CLS patch token.")

    mask = torch.ones(batch_size, num_tokens, device=image_tokens.device, dtype=torch.bool)

    mask[:, 0] = False

    return mask





def normalize_alpha(alpha: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Normalize sample confidence over the current mini-batch.



    Args:

        alpha: Raw sample confidence with shape [B].

        eps: Clamp value for the batch sum.



    Returns:

        Batch-normalized confidence with shape [B].

    """

    if alpha.dim() != 1:
        raise ValueError(f"alpha must have shape [B], got {tuple(alpha.shape)}.")
    return alpha / alpha.sum().clamp_min(eps)


def normalize_batch_weight(weight: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Normalize non-negative sample weights over the current mini-batch.

    Shapes:
        weight: Raw sample confidence with shape [B].

    Returns:
        Batch-normalized weight with shape [B] and sum approximately 1.

    Raises:
        ValueError: If all weights are zero/non-finite or the input shape is not [B].
    """
    if weight.dim() != 1:
        raise ValueError(f"weight must have shape [B], got {tuple(weight.shape)}.")
    orig_dtype = weight.dtype
    weight = torch.nan_to_num(weight.float(), nan=0.0, posinf=1.0, neginf=0.0)
    weight = weight.clamp(min=0.0)
    weight_sum = weight.sum()
    if weight_sum.detach().float().item() <= eps:
        return torch.full_like(weight, 1.0 / max(1, weight.numel())).to(dtype=orig_dtype)
    normalized = weight / weight_sum.clamp_min(eps)
    normalized = torch.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0)
    normalized = normalized / normalized.sum().clamp_min(eps)
    return normalized.to(dtype=orig_dtype)




def cawl_relative_alpha_gate(alpha: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Convert raw TCAW confidence into a CECA CAWL-style relative weight.

    Shapes:
        alpha: Raw sample confidence with shape [B].

    Returns:
        Relative CAWL weight with shape [B]. Uniform non-zero confidence maps
        to 1.0, then weights are clipped to CECA's existing CAWL range [0.2, 5.0].
    """
    if alpha.dim() != 1:
        raise ValueError(f"alpha must have shape [B], got {tuple(alpha.shape)}.")
    alpha_clamped = torch.nan_to_num(alpha.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(min=0.0)
    batch_mean = alpha_clamped.mean().clamp_min(eps)
    relative = alpha_clamped / batch_mean
    return relative.clamp(min=0.2, max=5.0).to(dtype=alpha.dtype)




def tcaw_weighted_loss(
    loss_s2t: torch.Tensor,

    loss_s2v: torch.Tensor,

    loss_t2v: torch.Tensor,

    alpha: torch.Tensor,

) -> torch.Tensor:

    """Compute CAWL/TCAW aggregate loss from per-sample components.



    Shapes:

        loss_s2t: [B]

        loss_s2v: [B]

        loss_t2v: [B]

        alpha: [B]

    The input alpha is a CECA CAWL-style relative weight. Values above 1.0 are
    intentionally allowed because the baseline CAWL branch uses the same
    w * (S2T + S2V) + (1 - w) * T2V form before batch mean reduction.
    """

    expected_shape = loss_s2t.shape

    for name, tensor in {

        "loss_s2v": loss_s2v,

        "loss_t2v": loss_t2v,

        "alpha": alpha,

    }.items():

        if tensor.shape != expected_shape:

            raise ValueError(

                f"{name} shape {tuple(tensor.shape)} does not match "

                f"loss_s2t shape {tuple(expected_shape)}."

            )

    alpha_weight = alpha.clamp(min=0.0).to(dtype=loss_s2t.dtype)
    per_sample = alpha_weight * (loss_s2t + loss_s2v) + (1.0 - alpha_weight) * loss_t2v
    return per_sample.mean()


def htcaw_weighted_loss(
    loss_s2t: torch.Tensor,
    loss_s2v: torch.Tensor,
    loss_t2v: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """Compute H-TCAW loss from CAWL rows and normalized hybrid weights.

    Shapes:
        loss_s2t: [B]
        loss_s2v: [B]
        loss_t2v: [B]
        weight: Batch-normalized H-TCAW sample weight [B], sum approximately 1.

    The reduction follows the current CECA merge-loss path, which applies a
    batch mean after composing per-sample CAWL terms.
    """
    expected_shape = loss_s2t.shape
    for name, tensor in {
        "loss_s2v": loss_s2v,
        "loss_t2v": loss_t2v,
        "weight": weight,
    }.items():
        if tensor.shape != expected_shape:
            raise ValueError(
                f"{name} shape {tuple(tensor.shape)} does not match "
                f"loss_s2t shape {tuple(expected_shape)}."
            )
    if not torch.isfinite(weight).all():
        raise ValueError("H-TCAW hybrid weight contains NaN or Inf values.")
    if torch.any(weight < 0):
        raise ValueError("H-TCAW hybrid weight must be non-negative.")
    weight = weight.to(dtype=loss_s2t.dtype)
    per_sample = weight * (loss_s2t + loss_s2v) + (1.0 - weight) * loss_t2v
    return per_sample.mean()




def masked_mean(values: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    mask = _broadcast_mask(_as_bool_mask(mask, "mask"), values, dim=values.dim() - 1)
    denom = mask.to(dtype=values.dtype).sum().clamp_min(eps)
    return (values * mask.to(dtype=values.dtype)).sum() / denom


def bhattacharyya_overlap(
    p_direct: torch.Tensor,
    p_indirect: torch.Tensor,
    query_mask: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute token-level Bhattacharyya overlap between two distributions.

    Shapes:
        p_direct: Direct S->T probabilities [B, Ns, Nt].
        p_indirect: Indirect S->V->T probabilities [B, Ns, Nt].
        query_mask: Valid query-token mask [B, Nt].

    Returns:
        Token confidence with shape [B, Ns] in [0, 1].
    """
    if p_direct.shape != p_indirect.shape:
        raise ValueError(
            f"p_direct shape {tuple(p_direct.shape)} and p_indirect shape "
            f"{tuple(p_indirect.shape)} must match."
        )
    if p_direct.dim() != 3:
        raise ValueError(
            f"correspondence tensors must have shape [B, Ns, Nt], got {tuple(p_direct.shape)}."
        )
    query_mask = _broadcast_mask(_as_bool_mask(query_mask, "query_mask"), p_direct, dim=-1)
    p = torch.nan_to_num(p_direct.float(), nan=0.0, posinf=0.0, neginf=0.0)
    q = torch.nan_to_num(p_indirect.float(), nan=0.0, posinf=0.0, neginf=0.0)
    p = p.clamp(min=0.0) * query_mask.to(dtype=torch.float32)
    q = q.clamp(min=0.0) * query_mask.to(dtype=torch.float32)
    token_bc = torch.sqrt(p.clamp_min(eps) * q.clamp_min(eps)).sum(dim=-1)
    token_bc = torch.nan_to_num(token_bc, nan=0.0, posinf=1.0, neginf=0.0)
    return token_bc.clamp(min=0.0, max=1.0)


def jensen_shannon_consistency(
    p_direct: torch.Tensor,

    p_indirect: torch.Tensor,

    query_mask: torch.Tensor,

    eps: float = 1e-8,

) -> Dict[str, torch.Tensor]:

    """Compare direct and indirect token correspondence distributions.



    Args:

        p_direct: Direct S->T probabilities with shape [B, Ns, Nt].

        p_indirect: Indirect S->V->T probabilities with shape [B, Ns, Nt].

        query_mask: Valid query-token mask with shape [B, Nt].

        eps: Log clamp value.



    Returns:

        A dict containing jsd [B, Ns] and token_confidence [B, Ns].

    """

    if p_direct.shape != p_indirect.shape:

        raise ValueError(

            f"p_direct shape {tuple(p_direct.shape)} and p_indirect shape "

            f"{tuple(p_indirect.shape)} must match."

        )

    if p_direct.dim() != 3:

        raise ValueError(

            f"correspondence tensors must have shape [B, Ns, Nt], got {tuple(p_direct.shape)}."

        )



    query_mask = _broadcast_mask(_as_bool_mask(query_mask, "query_mask"), p_direct, dim=-1)

    p = torch.nan_to_num(p_direct.float(), nan=0.0, posinf=0.0, neginf=0.0)
    q = torch.nan_to_num(p_indirect.float(), nan=0.0, posinf=0.0, neginf=0.0)
    p = p.clamp(min=0.0) * query_mask.to(dtype=torch.float32)
    q = q.clamp(min=0.0) * query_mask.to(dtype=torch.float32)
    m = 0.5 * (p + q)
    kl_pm = p * (torch.log(p.clamp_min(eps)) - torch.log(m.clamp_min(eps)))
    kl_qm = q * (torch.log(q.clamp_min(eps)) - torch.log(m.clamp_min(eps)))
    jsd = 0.5 * kl_pm.sum(dim=-1) + 0.5 * kl_qm.sum(dim=-1)
    jsd = torch.nan_to_num(jsd, nan=math.log(2.0), posinf=math.log(2.0), neginf=0.0)
    token_confidence = (1.0 - jsd / math.log(2.0)).clamp(min=0.0, max=1.0)
    token_confidence = torch.nan_to_num(token_confidence, nan=0.0, posinf=1.0, neginf=0.0)
    return {"jsd": jsd, "token_confidence": token_confidence}




def _validate_token_inputs(

    summary_tokens: torch.Tensor,

    query_tokens: torch.Tensor,

    image_tokens: torch.Tensor,

    summary_mask: torch.Tensor,

    query_mask: torch.Tensor,

    image_mask: torch.Tensor,

) -> None:

    for name, tensor in {

        "summary_tokens": summary_tokens,

        "query_tokens": query_tokens,

        "image_tokens": image_tokens,

    }.items():

        if tensor.dim() != 3:

            raise ValueError(f"{name} must have shape [B, N, D], got {tuple(tensor.shape)}.")



    batch_size = summary_tokens.size(0)

    embed_dim = summary_tokens.size(-1)

    if query_tokens.size(0) != batch_size or image_tokens.size(0) != batch_size:

        raise ValueError("summary, query, and image tokens must have the same batch size.")

    if query_tokens.size(-1) != embed_dim or image_tokens.size(-1) != embed_dim:

        raise ValueError("summary, query, and image tokens must share the same embedding dimension.")



    for name, (mask_tensor, expected_len) in {

        "summary_mask": (summary_mask, summary_tokens.size(1)),

        "query_mask": (query_mask, query_tokens.size(1)),

        "image_mask": (image_mask, image_tokens.size(1)),

    }.items():

        if mask_tensor.shape != (batch_size, expected_len):

            raise ValueError(

                f"{name} must have shape {(batch_size, expected_len)}, got "

                f"{tuple(mask_tensor.shape)}."

            )

        if torch.any(mask_tensor.to(dtype=torch.bool).sum(dim=-1) == 0):

            bad = torch.nonzero(mask_tensor.to(dtype=torch.bool).sum(dim=-1) == 0, as_tuple=False)

            raise ValueError(f"{name} has all-masked sample(s): {bad.flatten()[:8].tolist()}.")





def _distribution_sharpness_confidence(

    probs: torch.Tensor,

    query_mask: torch.Tensor,

    eps: float,

) -> torch.Tensor:

    query_mask_full = _broadcast_mask(_as_bool_mask(query_mask, "query_mask"), probs, dim=-1)

    probs = torch.nan_to_num(probs.float(), nan=0.0, posinf=0.0, neginf=0.0)
    probs = probs.clamp(min=0.0) * query_mask_full.to(dtype=torch.float32)
    entropy = -(probs * torch.log(probs.clamp_min(eps))).sum(dim=-1)
    entropy = torch.nan_to_num(entropy, nan=0.0, posinf=0.0, neginf=0.0)
    valid_counts = query_mask.to(dtype=torch.float32).sum(dim=-1, keepdim=True)
    denom = valid_counts.log().clamp_min(eps)
    confidence = 1.0 - entropy / denom
    confidence = torch.where(valid_counts <= 1, torch.ones_like(confidence), confidence)

    return confidence.clamp(min=0.0, max=1.0)





def _masked_sample_mean(

    values: torch.Tensor,

    sample_mask: torch.Tensor,

    eps: float,

) -> torch.Tensor:

    values = torch.nan_to_num(values.float(), nan=0.0, posinf=1.0, neginf=0.0)
    sample_mask_f = sample_mask.to(dtype=values.dtype)
    denom = sample_mask_f.sum(dim=-1).clamp_min(eps)
    return (values * sample_mask_f).sum(dim=-1) / denom




def _tensor_stats(values: torch.Tensor, mask: torch.Tensor, prefix: str) -> Dict[str, torch.Tensor]:

    mask = _broadcast_mask(_as_bool_mask(mask, "mask"), values, dim=values.dim() - 1)

    selected = torch.nan_to_num(
        values.detach().float(),
        nan=0.0,
        posinf=TCAW_FEATURE_CLAMP,
        neginf=-TCAW_FEATURE_CLAMP,
    )[mask]
    if selected.numel() == 0:

        raise ValueError(f"Cannot compute stats for {prefix}: mask selected zero values.")

    return {

        f"{prefix}_mean": selected.mean(),

        f"{prefix}_std": selected.std(unbiased=False),

        f"{prefix}_min": selected.min(),

        f"{prefix}_max": selected.max(),

    }





def compute_tcaw_alpha(
    summary_tokens: torch.Tensor,

    query_tokens: torch.Tensor,

    image_tokens: torch.Tensor,

    summary_mask: torch.Tensor,

    query_mask: torch.Tensor,

    image_mask: torch.Tensor,

    tau: float,

    confidence_mode: str = "hybrid_bc",
    eps: float = 1e-8,
) -> Dict[str, torch.Tensor]:
    """Compute token-level triangular consistency confidence.

    Shapes:
        summary_tokens: [B, Ns, D]
        query_tokens: [B, Nt, D]

        image_tokens: [B, Nv, D]

        summary_mask: [B, Ns]

        query_mask: [B, Nt]

        image_mask: [B, Nv]


    Returns:
        Dict with P_st [B, Ns, Nt], P_sv [B, Ns, Nv], P_vt [B, Nv, Nt],
        P_st_indirect [B, Ns, Nt], token_confidence [B, Ns], alpha [B],
        alpha_tilde [B], and detached scalar stats. In hybrid_bc mode,
        token_confidence is Bhattacharyya overlap and alpha is detached.
        In triangular_jsd mode, token_confidence is the legacy JSD mapping.
    """
    confidence_mode = confidence_mode.lower()
    if confidence_mode == "triangular":
        confidence_mode = "triangular_jsd"
    allowed_modes = {"triangular_jsd", "hybrid_bc"}
    if confidence_mode not in allowed_modes:
        raise ValueError(
            f"Unsupported token confidence_mode '{confidence_mode}'. "
            f"Expected one of {sorted(allowed_modes)}."

        )



    summary_mask = _as_bool_mask(summary_mask, "summary_mask")

    query_mask = _as_bool_mask(query_mask, "query_mask")

    image_mask = _as_bool_mask(image_mask, "image_mask")

    _validate_token_inputs(

        summary_tokens, query_tokens, image_tokens, summary_mask, query_mask, image_mask

    )



    tau_tensor = torch.as_tensor(tau, dtype=torch.float32, device=summary_tokens.device)

    if torch.any(tau_tensor <= 0):

        raise ValueError(f"tau must be positive, got {tau}.")



    s_norm = F.normalize(_finite_clamp(summary_tokens, TCAW_FEATURE_CLAMP), dim=-1, eps=eps)
    t_norm = F.normalize(_finite_clamp(query_tokens, TCAW_FEATURE_CLAMP), dim=-1, eps=eps)
    v_norm = F.normalize(_finite_clamp(image_tokens, TCAW_FEATURE_CLAMP), dim=-1, eps=eps)


    logits_st = (s_norm @ t_norm.transpose(-1, -2)) / tau_tensor
    p_st = masked_softmax(logits_st, query_mask, dim=-1, eps=eps)

    logits_sv = (s_norm @ v_norm.transpose(-1, -2)) / tau_tensor
    p_sv = masked_softmax(logits_sv, image_mask, dim=-1, eps=eps)

    logits_vt = (v_norm @ t_norm.transpose(-1, -2)) / tau_tensor
    p_vt = masked_softmax(logits_vt, query_mask, dim=-1, eps=eps)


    p_st_indirect = p_sv @ p_vt
    query_mask_view = query_mask[:, None, :].to(dtype=p_st_indirect.dtype)
    p_st_indirect = p_st_indirect * query_mask_view
    p_st_indirect = torch.nan_to_num(p_st_indirect, nan=0.0, posinf=0.0, neginf=0.0)
    p_st_indirect = p_st_indirect / p_st_indirect.sum(dim=-1, keepdim=True).clamp_min(eps)
    p_st_indirect = torch.nan_to_num(p_st_indirect, nan=0.0, posinf=0.0, neginf=0.0)


    token_bc = bhattacharyya_overlap(p_st, p_st_indirect, query_mask, eps=eps)
    jsd = None
    triangular_jsd_confidence = None
    if confidence_mode == "hybrid_bc":
        token_confidence = token_bc
    else:
        js = jensen_shannon_consistency(p_st, p_st_indirect, query_mask, eps=eps)
        jsd = js["jsd"]
        triangular_jsd_confidence = js["token_confidence"]
        token_confidence = triangular_jsd_confidence

    alpha_raw = _masked_sample_mean(token_confidence, summary_mask, eps=eps)
    alpha = alpha_raw.detach() if confidence_mode == "hybrid_bc" else alpha_raw
    alpha_tilde = normalize_batch_weight(alpha, eps=eps)

    direct_indirect_cosine = F.cosine_similarity(p_st, p_st_indirect, dim=-1, eps=eps)
    direct_indirect_cosine = torch.nan_to_num(
        direct_indirect_cosine, nan=0.0, posinf=1.0, neginf=-1.0
    )
    stats: Dict[str, torch.Tensor] = {}
    stats.update(_tensor_stats(alpha, torch.ones_like(alpha, dtype=torch.bool), "alpha_tcaw"))
    stats.update(_tensor_stats(alpha, torch.ones_like(alpha, dtype=torch.bool), "alpha_tri"))
    stats.update(_tensor_stats(token_confidence, summary_mask, "token_confidence"))
    stats.update(_tensor_stats(token_bc, summary_mask, "bhattacharyya_overlap"))
    stats.update(
        {
            "direct_indirect_cosine_mean": direct_indirect_cosine.detach().float()[summary_mask].mean(),
            "summary_valid_tokens_mean": summary_mask.detach().float().sum(dim=-1).mean(),
            "query_valid_tokens_mean": query_mask.detach().float().sum(dim=-1).mean(),
            "image_valid_tokens_mean": image_mask.detach().float().sum(dim=-1).mean(),
        }
    )
    if jsd is not None:
        stats.update(
            {
                "triangular_jsd_mean": jsd.detach().float()[summary_mask].mean(),
                "triangular_jsd_std": jsd.detach().float()[summary_mask].std(unbiased=False),
                "triangular_jsd_has_nonfinite": (~torch.isfinite(jsd.detach())).any().float(),
            }
        )

    result: Dict[str, torch.Tensor] = {
        "P_st": p_st,
        "P_sv": p_sv,
        "P_vt": p_vt,
        "P_st_indirect": p_st_indirect,
        "token_confidence": token_confidence,
        "token_bc": token_bc,
        "alpha": alpha,
        "alpha_raw": alpha_raw,
        "alpha_tri": alpha,
        "alpha_tilde": alpha_tilde,
        "direct_indirect_cosine": direct_indirect_cosine,
    }
    if jsd is not None and triangular_jsd_confidence is not None:
        result.update(
            {
                "jsd": jsd,
                "triangular_token_confidence": triangular_jsd_confidence,
            }
        )
    result.update(stats)
    return result




def detached_alpha_stats(alpha: torch.Tensor, prefix: str = "alpha_tcaw") -> Dict[str, torch.Tensor]:

    """Return detached stats for raw sample alpha with shape [B]."""

    return _tensor_stats(alpha, torch.ones_like(alpha, dtype=torch.bool), prefix)

