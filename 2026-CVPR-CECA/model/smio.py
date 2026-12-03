import torch
import torch.nn as nn
import torch.nn.functional as F


class Fp32LayerNorm(nn.LayerNorm):
    def forward(self, x):
        y = F.layer_norm(
            x.float(),
            self.normalized_shape,
            self.weight.float() if self.weight is not None else None,
            self.bias.float() if self.bias is not None else None,
            self.eps,
        )
        return y.to(x.dtype)


class SummaryModulatedInteractionOperator(nn.Module):
    """Summary-conditioned low-rank visual interaction operator.

    SMIO treats the MLLM summary as a derived semantic interpretation of the
    image, not as an equally authoritative modality. It therefore never runs
    image-summary cross-attention and never injects summary features directly
    into image tokens. For each low-rank channel r, the correction is

        m_r(S) * (LN(V_i)^T a_r) * b_r

    so a strong summary modulation cannot create a large visual correction
    unless the corresponding visual evidence is present in the image token.
    This preserves the safety property that hallucinated summary content is
    suppressed when V has little support along the learned source direction.

    This is not FiLM: SMIO does not compute gamma(S) * V + beta(S). The summary
    modulates learned visual source-to-target interaction channels.
    """

    def __init__(
        self,
        embed_dim: int = 512,
        rank: int = 8,
        eta: float = 0.10,
        dropout: float = 0.10,
        eps: float = 1e-8,
    ):
        super().__init__()
        if rank <= 0:
            raise ValueError("rank must be positive.")
        if eta < 0:
            raise ValueError("eta must be non-negative.")
        if dropout < 0 or dropout >= 1:
            raise ValueError("dropout must be in [0, 1).")

        self.embed_dim = int(embed_dim)
        self.rank = int(rank)
        self.eta = float(eta)
        self.eps = float(eps)

        self.source_directions = nn.Parameter(torch.empty(self.rank, self.embed_dim))
        self.target_directions = nn.Parameter(torch.empty(self.rank, self.embed_dim))
        self.summary_directions = nn.Parameter(torch.empty(self.rank, self.embed_dim))

        self.visual_norm = Fp32LayerNorm(self.embed_dim)
        self.summary_norm = Fp32LayerNorm(self.embed_dim)
        self.dropout = nn.Dropout(dropout)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.source_directions)
        nn.init.xavier_uniform_(self.summary_directions)
        nn.init.xavier_uniform_(self.target_directions)
        with torch.no_grad():
            self.target_directions.mul_(0.01)

    def _check_inputs(self, image_tokens, summary_global, static_modulation):
        if image_tokens.dim() != 3:
            raise ValueError("image_tokens must have shape [B, Nv, D].")
        if image_tokens.size(-1) != self.embed_dim:
            raise ValueError(
                f"image token dim {image_tokens.size(-1)} does not match "
                f"SMIO embed_dim {self.embed_dim}."
            )
        if not static_modulation:
            if summary_global is None:
                raise ValueError("summary_global is required for full SMIO.")
            if summary_global.dim() != 2:
                raise ValueError("summary_global must have shape [B, D].")
            if summary_global.size(0) != image_tokens.size(0):
                raise ValueError("image_tokens and summary_global batch size must match.")
            if summary_global.size(-1) != self.embed_dim:
                raise ValueError(
                    f"summary dim {summary_global.size(-1)} does not match "
                    f"SMIO embed_dim {self.embed_dim}."
                )

    def _stats(self, image_tokens, output, delta, modulation):
        image_f = image_tokens.detach().float()
        output_f = output.detach().float()
        delta_f = delta.detach().float()
        update_f = delta_f * self.eta
        modulation_f = modulation.detach().float()

        pooled_input = image_f.mean(dim=1)
        pooled_output = output_f.mean(dim=1)
        cosine = F.cosine_similarity(
            pooled_input,
            pooled_output,
            dim=-1,
            eps=self.eps,
        ).mean()

        return {
            "smio/modulation_mean": modulation_f.mean(),
            "smio/modulation_abs_mean": modulation_f.abs().mean(),
            "smio/modulation_std": modulation_f.std(unbiased=False),
            "smio/modulation_min": modulation_f.min(),
            "smio/modulation_max": modulation_f.max(),
            "smio/visual_norm": image_f.norm(dim=-1).mean(),
            "smio/delta_norm": delta_f.norm(dim=-1).mean(),
            "smio/output_norm": output_f.norm(dim=-1).mean(),
            "smio/delta_to_visual_ratio": update_f.norm() / (image_f.norm() + self.eps),
            "smio/input_output_cosine": cosine,
        }

    def forward(
        self,
        image_tokens,
        summary_global=None,
        return_stats: bool = False,
        static_modulation: bool = False,
    ):
        self._check_inputs(image_tokens, summary_global, static_modulation)
        input_dtype = image_tokens.dtype

        v_float = image_tokens.float()
        v_norm = self.visual_norm(v_float)

        if static_modulation:
            modulation = torch.ones(
                image_tokens.size(0),
                self.rank,
                device=image_tokens.device,
                dtype=v_norm.dtype,
            )
        else:
            s_norm = self.summary_norm(summary_global.float())
            modulation = torch.tanh(
                F.linear(s_norm, self.summary_directions.float())
            )

        visual_evidence = torch.einsum(
            "bnd,rd->bnr",
            v_norm,
            self.source_directions.float(),
        )
        interaction = visual_evidence * modulation.unsqueeze(1)
        delta = torch.einsum(
            "bnr,rd->bnd",
            interaction,
            self.target_directions.float(),
        )
        delta = self.dropout(delta)
        output = (v_float + self.eta * delta).to(dtype=input_dtype)

        if return_stats:
            return output, self._stats(image_tokens, output, delta, modulation)
        return output
