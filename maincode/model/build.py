from model import objectives
from .ChatCrossEmbeddingLayer import TexualEmbeddingLayer, VisualEmbeddingLayer
#from .CrossEmbeddingLayer_tse import TexualEmbeddingLayer, VisualEmbeddingLayer
from .clip_model import build_CLIP_from_openai_pretrained, convert_weights
from .smio import SummaryModulatedInteractionOperator
from .tcaw import (
    build_image_patch_mask,
    build_text_content_mask,
    compute_tcaw_alpha,
    cawl_relative_alpha_gate,
    detached_alpha_stats,
    htcaw_weighted_loss,
    normalize_batch_weight,
    tcaw_weighted_loss,
)
import torch
import torch.nn as nn

def l2norm(X, dim=-1, eps=1e-8):
    """L2-normalize columns of X
    """
    norm = torch.pow(X, 2).sum(dim=dim, keepdim=True).sqrt() + eps
    X = torch.div(X, norm)
    return X


def _normalize_mixer_type(mixer_type):
    mixer_type = str(mixer_type).strip().lower().replace("-", "_")
    aliases = {
        "identity": "none",
        "off": "none",
        "no_mixer": "none",
        "nomixer": "none",
        "static": "static_low_rank",
        "static_lowrank": "static_low_rank",
        "low_rank_static": "static_low_rank",
    }
    mixer_type = aliases.get(mixer_type, mixer_type)
    valid = {"bcm", "none", "static_low_rank", "smio"}
    if mixer_type not in valid:
        raise ValueError(
            f"Unsupported mixer_type: {mixer_type}. Expected one of {sorted(valid)}."
        )
    return mixer_type

class RDE(nn.Module):
    def __init__(self, args, num_classes=11003):
        super().__init__()
        self.args = args
        self.num_classes = num_classes
        self._set_task()

        self.base_model, base_cfg = build_CLIP_from_openai_pretrained(args.pretrain_choice, args.img_size, args.stride_size)
        self.embed_dim = base_cfg['embed_dim']
        self.logit_scale = torch.ones([]) * (1 / args.temperature)
        self.mixer_type = _normalize_mixer_type(getattr(args, "mixer_type", "bcm"))
        #self.QFormer = TwoBranchFeatureExtractor(ratio_img=0.3, ratio_txt=0.3)
        self.visul_emb_layer = VisualEmbeddingLayer(
            ratio=1.0,
            use_adaptive_gate=getattr(args, "use_adaptive_gate", False),
        )
        self.texual_emb_layer = TexualEmbeddingLayer(
            ratio=1.0,
            use_adaptive_gate=getattr(args, "use_adaptive_gate", False),
        )
        if self.mixer_type in {"smio", "static_low_rank"}:
            self.visual_smio = SummaryModulatedInteractionOperator(
                embed_dim=self.embed_dim,
                rank=int(getattr(args, "smio_rank", 8)),
                eta=float(getattr(args, "smio_eta", 0.10)),
                dropout=float(getattr(args, "smio_dropout", 0.10)),
            )
        else:
            self.visual_smio = None
        self.tcaw_enabled = bool(getattr(args, "tcaw_enabled", True))
        self.tcaw_confidence_mode = getattr(args, "tcaw_confidence_mode", "hybrid_bc")
        if self.tcaw_confidence_mode == "triangular":
            self.tcaw_confidence_mode = "triangular_jsd"
        self.tcaw_token_temperature = float(getattr(args, "tcaw_token_temperature", 0.07))
        self.tcaw_blend_weight = float(getattr(args, "tcaw_blend_weight", 0.30))
        valid_confidence_modes = {"cawl", "triangular_jsd", "hybrid_bc"}
        if self.tcaw_confidence_mode not in valid_confidence_modes:
            raise ValueError(
                f"Unsupported tcaw_confidence_mode: {self.tcaw_confidence_mode}. "
                f"Expected one of {sorted(valid_confidence_modes)}."
            )
        if self.tcaw_token_temperature <= 0:
            raise ValueError("tcaw_token_temperature must be positive.")
        if not 0.0 <= self.tcaw_blend_weight <= 1.0:
            raise ValueError("tcaw_blend_weight must be in [0, 1].")

        if 'TAL' in self.current_task:
            loss_type = 'TAL'
        elif 'TRL' in self.current_task:
            loss_type = 'TRL'
        elif 'InfoNCE' in self.current_task:
            loss_type = 'InfoNCE'
        elif 'SDM' in self.current_task:
            loss_type = 'SDM'
        else:
            exit()
        self.loss_type = loss_type

    def _set_task(self):
        loss_names = self.args.loss_names
        self.current_task = [l.strip() for l in loss_names.split('+')]
        print(f'Training Model with {self.current_task} tasks')

    def encode_chat(self,chat):
        x,attn = self.base_model.encode_text(chat)
        return x,attn

    def encode_image(self, image):
        x, _ = self.base_model.encode_image(image)
        return x[:, 0, :].float()

    def encode_text(self, text):
        x, _ = self.base_model.encode_text(text.long())
        row = torch.arange(x.shape[0], device=x.device)
        return x[row, text.argmax(dim=-1)].float()

    def _select_text_eos(self, text_feats, text_ids):
        row = torch.arange(text_feats.shape[0], device=text_feats.device)
        return text_feats[row, text_ids.argmax(dim=-1)].float()

    def encode_image_tse(self, image):
        x,atten_i = self.base_model.encode_image(image)
        i_tse_f = self.visul_emb_layer(x, atten_i)
        return i_tse_f.float()

    def encode_text_tse(self, text):
        x,atten_t = self.base_model.encode_text(text.long())
        t_tse_f = self.texual_emb_layer(x, text, atten_t)
        return t_tse_f.float()

    def encode_chat_tse(self,image,chat):
        x,attn_i,y,attn_c = self.base_model(image,chat)
        i_tse_f, c_tse_f, _ = self._encode_refined_gallery_features(
            x,
            attn_i,
            y,
            attn_c,
            chat,
            cond_ratio=1.0,
            return_smio_stats=False,
        )
        return i_tse_f.float(),c_tse_f.float()

    def _encode_refined_gallery_features(
        self,
        image_feats,
        atten_i,
        chat_feats,
        atten_c,
        chat_ids,
        cond_ratio,
        return_smio_stats=False,
    ):
        if self.mixer_type == "bcm":
            i_tse_f = self.visul_emb_layer(
                image_feats,
                atten_i,
                cond_features=chat_feats,
                cond_atten=atten_c,
                text_ids=chat_ids,
                use_cond=True,
                cond_ratio=cond_ratio,
            )
            c_tse_f = self.texual_emb_layer(
                chat_feats,
                chat_ids,
                atten_c,
                cond_features=image_feats,
                cond_atten=atten_i,
                use_cond=True,
                cond_ratio=cond_ratio,
            )
            return i_tse_f.float(), c_tse_f.float(), {}

        c_tse_f = self.texual_emb_layer(chat_feats, chat_ids, atten_c)
        refined_image_tokens = image_feats
        smio_stats = {}

        if self.mixer_type in {"smio", "static_low_rank"}:
            summary_global = self._select_text_eos(chat_feats, chat_ids)
            smio_result = self.visual_smio(
                image_feats,
                summary_global,
                return_stats=return_smio_stats,
                static_modulation=self.mixer_type == "static_low_rank",
            )
            if return_smio_stats:
                refined_image_tokens, smio_stats = smio_result
            else:
                refined_image_tokens = smio_result

        i_tse_f = self.visul_emb_layer(refined_image_tokens, atten_i)
        return i_tse_f.float(), c_tse_f.float(), smio_stats

    def _encode_training_features(self, batch):
        images = batch['images']
        caption_ids = batch['caption_ids']
        chat_ids = batch['chat_ids']
        image_feats, atten_i, text_feats, atten_t = self.base_model(images, caption_ids)
        chat_feats,atten_c = self.encode_chat(chat_ids)
        i_feats = image_feats[:, 0, :].float()
        # i_feats = image_feats.float() # for CLIP ResNet visual model
        text_row = torch.arange(text_feats.shape[0], device=text_feats.device)
        chat_row = torch.arange(chat_feats.shape[0], device=chat_feats.device)
        t_feats = text_feats[text_row, caption_ids.argmax(dim=-1)].float()
        c_feats = chat_feats[chat_row, chat_ids.argmax(dim=-1)].float()
        merge_feats = 0.3*c_feats+0.7*i_feats
        #merge_feats = i_feats
        i_tse_f, c_tse_f, smio_stats = self._encode_refined_gallery_features(
            image_feats,
            atten_i,
            chat_feats,
            atten_c,
            chat_ids,
            cond_ratio=0.3,
            return_smio_stats=True,
        )
        t_tse_f = self.texual_emb_layer(text_feats, caption_ids, atten_t)
        merge_tse_f = 0.3*c_tse_f+0.7*i_tse_f
        feats = {
            "image_feats": image_feats,
            "atten_i": atten_i,
            "text_feats": text_feats,
            "atten_t": atten_t,
            "chat_feats": chat_feats,
            "atten_c": atten_c,
            "i_feats": i_feats,
            "t_feats": t_feats,
            "c_feats": c_feats,
            "merge_feats": merge_feats,
            "i_tse_f": i_tse_f,
            "c_tse_f": c_tse_f,
            "t_tse_f": t_tse_f,
            "merge_tse_f": merge_tse_f,
            "smio_stats": smio_stats,
        }
        return feats

    @torch.no_grad()
    def compute_per_loss(self, batch):
        feats = self._encode_training_features(batch)
        return objectives.compute_rbs_per_sample(
            feats["merge_feats"], feats["t_feats"],
            feats["merge_tse_f"], feats["t_tse_f"],
            batch['pids'],
            margin=self.args.margin, tau=self.args.tau,
            loss_type=self.loss_type, logit_scale=self.logit_scale,
        )

    def forward(self, batch):
        ret = dict()
        ret.update({'temperature': 1 / self.logit_scale})

        feats = self._encode_training_features(batch)
        ret.update(feats.get("smio_stats", {}))
        i_feats = feats["i_feats"]
        t_feats = feats["t_feats"]
        c_feats = feats["c_feats"]
        merge_feats = feats["merge_feats"]
        t_tse_f = feats["t_tse_f"]
        merge_tse_f = feats["merge_tse_f"]
        #label_hat = batch['label_hat'].to(i_feats.device)

        loss1,loss2 = objectives.compute_rbs(merge_feats, t_feats, merge_tse_f, t_tse_f, batch['pids'], \
                                               margin=self.args.margin,tau=self.args.tau,\
                                                loss_type=self.loss_type,logit_scale=self.logit_scale)
        cawl_logit_scale_pivot = 50.0
        cawl_logit_scale_ti = 50.0
        tcaw_tau = self.tcaw_token_temperature
        if self.tcaw_enabled:
            cawl = objectives.compute_gate_infonce_components_from_feats(
                c_feats,
                t_feats,
                i_feats,
                batch['pids'],
                logit_scale_pivot=cawl_logit_scale_pivot,
                logit_scale_ti=cawl_logit_scale_ti,
                gamma=1.0,
                symmetric_ti=True,
                clip_w=(0.2, 5.0),
            )
            if self.tcaw_confidence_mode == "cawl":
                alpha_raw = (cawl["p_s2t"] * cawl["p_s2v"]).sqrt()
                alpha_for_loss = cawl["baseline_weight"].to(dtype=cawl["loss_s2t"].dtype)
                loss3 = cawl["baseline_per_sample"].mean()
                ret.update(detached_alpha_stats(alpha_raw, prefix="alpha_tcaw"))
                ret.update(detached_alpha_stats(alpha_for_loss, prefix="alpha_cawl_weight"))
            else:
                summary_mask = build_text_content_mask(batch['chat_ids'])
                query_mask = build_text_content_mask(batch['caption_ids'])
                image_mask = build_image_patch_mask(feats["image_feats"])
                tcaw = compute_tcaw_alpha(
                    summary_tokens=feats["chat_feats"],
                    query_tokens=feats["text_feats"],
                    image_tokens=feats["image_feats"],
                    summary_mask=summary_mask,
                    query_mask=query_mask,
                    image_mask=image_mask,
                    tau=tcaw_tau,
                    confidence_mode=self.tcaw_confidence_mode,
                )
                alpha_cawl = (cawl["p_s2t"] * cawl["p_s2v"]).sqrt()
                if self.tcaw_confidence_mode == "triangular_jsd":
                    alpha_for_loss = cawl_relative_alpha_gate(tcaw["alpha"]).to(
                        dtype=cawl["loss_s2t"].dtype
                    )
                    loss3 = tcaw_weighted_loss(
                        cawl["loss_s2t"],
                        cawl["loss_s2v"],
                        cawl["loss_t2v"],
                        alpha_for_loss,
                    )
                    ret.update(detached_alpha_stats(alpha_for_loss, prefix="alpha_tcaw_gate"))
                else:
                    weight_cawl = normalize_batch_weight(alpha_cawl).to(
                        dtype=cawl["loss_s2t"].dtype
                    )
                    weight_tri = normalize_batch_weight(tcaw["alpha"]).to(
                        dtype=cawl["loss_s2t"].dtype
                    )
                    beta = merge_feats.new_tensor(self.tcaw_blend_weight)
                    weight_hybrid = (1.0 - beta) * weight_cawl + beta * weight_tri
                    weight_hybrid = normalize_batch_weight(weight_hybrid).to(
                        dtype=cawl["loss_s2t"].dtype
                    )
                    loss3 = htcaw_weighted_loss(
                        cawl["loss_s2t"],
                        cawl["loss_s2v"],
                        cawl["loss_t2v"],
                        weight_hybrid,
                    )
                    ret.update(detached_alpha_stats(alpha_cawl, prefix="alpha_cawl"))
                    ret.update(detached_alpha_stats(tcaw["alpha"], prefix="alpha_tri"))
                    ret.update(detached_alpha_stats(weight_cawl, prefix="weight_cawl"))
                    ret.update(detached_alpha_stats(weight_tri, prefix="weight_tri"))
                    ret.update(detached_alpha_stats(weight_hybrid, prefix="weight_hybrid"))
                    ret.update({'tcaw_blend_weight': beta.detach()})
                    ret.update({
                        'tcaw_token_temperature': merge_feats.new_tensor(
                            self.tcaw_token_temperature
                        )
                    })
                for key, value in tcaw.items():
                    if key in {
                        "alpha_tcaw_mean",
                        "alpha_tcaw_std",
                        "alpha_tcaw_min",
                        "alpha_tcaw_max",
                        "token_confidence_mean",
                        "token_confidence_std",
                        "token_confidence_min",
                        "token_confidence_max",
                        "alpha_tri_mean",
                        "alpha_tri_std",
                        "alpha_tri_min",
                        "alpha_tri_max",
                        "bhattacharyya_overlap_mean",
                        "bhattacharyya_overlap_std",
                        "bhattacharyya_overlap_min",
                        "bhattacharyya_overlap_max",
                        "triangular_jsd_mean",
                        "triangular_jsd_std",
                        "triangular_jsd_has_nonfinite",
                        "direct_indirect_cosine_mean",
                        "summary_valid_tokens_mean",
                        "query_valid_tokens_mean",
                        "image_valid_tokens_mean",
                    }:
                        ret.update({key: value})
            ret.update({'loss_tcaw': loss3})
        else:
            loss3,_ = objectives.compute_gate_infonce_per_from_feats(c_feats,t_feats,i_feats,batch['pids'],logit_scale_pivot=cawl_logit_scale_pivot, logit_scale_ti=cawl_logit_scale_ti,
    gamma=1.0, symmetric_ti=True, clip_w=(0.2, 5.0))

            loss3 = loss3.mean()

        total_loss = loss1 + loss2 + loss3
        main_ceca_loss = total_loss

        ret.update({'bge_loss':loss1})
        ret.update({'tse_loss':loss2})
        ret.update({'merge_loss':loss3})
        ret.update({'ceca_main_loss': main_ceca_loss})

        ret.update({'loss_total': total_loss})
        return ret


def build_model(args, num_classes=11003):
    model = RDE(args, num_classes)
    # covert model to fp16
    convert_weights(model)
    return model
