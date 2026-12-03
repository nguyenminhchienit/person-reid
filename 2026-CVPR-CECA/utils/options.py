import argparse
import json
from typing import Any, Dict

import yaml


def _flatten_config(config: Dict[str, Any]) -> Dict[str, Any]:
    flat: Dict[str, Any] = {}
    for key, value in config.items():
        if not isinstance(value, dict):
            flat[key] = value

    model_cfg = config.get("MODEL", {})
    if isinstance(model_cfg, dict):
        if "MIXER_TYPE" in model_cfg:
            flat["mixer_type"] = model_cfg["MIXER_TYPE"]
        tcaw_cfg = model_cfg.get("TCAW", {})
        if isinstance(tcaw_cfg, dict):
            mapping = {
                "ENABLED": "tcaw_enabled",
                "CONFIDENCE_MODE": "tcaw_confidence_mode",
                "TOKEN_TEMPERATURE": "tcaw_token_temperature",
                "BLEND_WEIGHT": "tcaw_blend_weight",
            }
            for source_key, target_key in mapping.items():
                if source_key in tcaw_cfg:
                    flat[target_key] = tcaw_cfg[source_key]
    smio_cfg = config.get("SMIO", {})
    if isinstance(smio_cfg, dict):
        mapping = {
            "RANK": "smio_rank",
            "ETA": "smio_eta",
            "DROPOUT": "smio_dropout",
        }
        for source_key, target_key in mapping.items():
            if source_key in smio_cfg:
                flat[target_key] = smio_cfg[source_key]
    return flat


def _load_config_defaults(config_file: str) -> Dict[str, Any]:
    if not config_file:
        return {}
    with open(config_file, "r") as f:
        loaded = yaml.load(f, Loader=yaml.FullLoader) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Config file must contain a YAML mapping: {config_file}")
    return _flatten_config(loaded)


def get_args():
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config_file", default="", type=str)
    config_args, _ = config_parser.parse_known_args()
    config_defaults = _load_config_defaults(config_args.config_file)

    parser = argparse.ArgumentParser(description="IRRA Args", parents=[config_parser])

    parser.add_argument("--noisy_rate", default=0.0, type=float)
    parser.add_argument("--noisy_file", default='./noiseindex/CUHK-PEDES_0.0.npy', type=str)
    parser.add_argument("--tau", default=0.015, type=float)

    parser.add_argument("--select_ratio", default=0.3, type=float)

    parser.add_argument("--margin", default=0.1, type=float)



    ######################## general settings ########################

    parser.add_argument("--local_rank", default=0, type=int)

    parser.add_argument("--name", default="baseline", help="experiment name to save")
    parser.add_argument("--output_dir", default="logs")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--log_period", type=int, default=100)
    parser.add_argument("--eval_period", type=int, default=1)
    parser.add_argument("--val_dataset", default="test") # use val set when evaluate, if test use test set

    parser.add_argument("--resume", default=False, action='store_true')

    parser.add_argument("--resume_ckpt_file", default="", help='resume from ...')



    ######################## model general settings ########################

    parser.add_argument("--pretrain_choice", default='ViT-B/16') # whether use pretrained model

    parser.add_argument("--temperature", type=float, default=0.02, help="initial temperature value, if 0, don't use temperature")
    parser.add_argument(
        "--mixer_type",
        default="bcm",
        choices=["bcm", "none", "no_mixer", "static_low_rank", "smio"],
        help="refined gallery mixer: bcm, none, static_low_rank, or smio",
    )
    parser.add_argument("--smio_rank", default=8, type=int)
    parser.add_argument("--smio_eta", default=0.10, type=float)
    parser.add_argument("--smio_dropout", default=0.10, type=float)

    parser.add_argument("--img_aug", default=False, action='store_true')

    parser.add_argument("--txt_aug", default=False, action='store_true')



    ## cross modal transfomer setting

    parser.add_argument("--cmt_depth", type=int, default=4, help="cross modal transformer self attn layers")

    parser.add_argument("--masked_token_rate", type=float, default=0.8, help="masked token rate for mlm task")

    parser.add_argument("--masked_token_unchanged_rate", type=float, default=0.1, help="masked token unchanged rate")

    parser.add_argument("--lr_factor", type=float, default=5.0, help="lr factor for random init self implement module")



    ######################## loss settings ########################
    parser.add_argument("--loss_names", default='TAL', help="which loss to use ['mlm', 'cmpm', 'id', 'itc', 'sdm']")
    parser.add_argument("--tcaw_enabled", dest="tcaw_enabled", action="store_true")
    parser.add_argument("--no_tcaw", dest="tcaw_enabled", action="store_false")
    parser.add_argument(
        "--tcaw_confidence_mode",
        default="hybrid_bc",
        choices=["cawl", "triangular_jsd", "hybrid_bc"],
    )
    parser.add_argument("--tcaw_token_temperature", default=0.07, type=float)
    parser.add_argument("--tcaw_blend_weight", default=0.30, type=float)
    parser.add_argument("--use_adaptive_gate", default=False, action='store_true')

    ######################## vison trainsformer settings ########################
    parser.add_argument("--img_size", type=tuple, default=(384, 128))

    parser.add_argument("--stride_size", type=int, default=16)



    ######################## text transformer settings ########################

    parser.add_argument("--text_length", type=int, default=77)

    parser.add_argument("--vocab_size", type=int, default=49408)



    ######################## solver ########################

    parser.add_argument("--optimizer", type=str, default="Adam", help="[SGD, Adam, Adamw]")

    parser.add_argument("--lr", type=float, default=1e-5)

    parser.add_argument("--bias_lr_factor", type=float, default=2.)

    parser.add_argument("--momentum", type=float, default=0.9)

    parser.add_argument("--weight_decay", type=float, default=4e-5)

    parser.add_argument("--weight_decay_bias", type=float, default=0.)

    parser.add_argument("--alpha", type=float, default=0.9)

    parser.add_argument("--beta", type=float, default=0.999)

    

    ######################## scheduler ########################

    parser.add_argument("--num_epoch", type=int, default=60)

    parser.add_argument("--milestones", type=int, nargs='+', default=(20, 50))

    parser.add_argument("--gamma", type=float, default=0.1)

    parser.add_argument("--warmup_factor", type=float, default=0.1)

    parser.add_argument("--warmup_epochs", type=int, default=5)

    parser.add_argument("--warmup_method", type=str, default="linear")

    parser.add_argument("--lrscheduler", type=str, default="cosine")

    parser.add_argument("--target_lr", type=float, default=0)

    parser.add_argument("--power", type=float, default=0.9)



    ######################## dataset ########################

    parser.add_argument("--dataset_name", default="CUHK-PEDES", help="[CUHK-PEDES, ICFG-PEDES, RSTPReid]")

    parser.add_argument("--sampler", default="random", help="choose sampler from [identity, random]")
    parser.add_argument("--num_instance", type=int, default=4)

    parser.add_argument("--root_dir", default="/data/zh_2023/text-image_retrival")

    parser.add_argument("--batch_size", type=int, default=128)

    parser.add_argument("--test_batch_size", type=int, default=512)

    parser.add_argument("--num_workers", type=int, default=12)

    parser.add_argument("--test", dest='training', default=True, action='store_false')

    parser.add_argument(

    "--dataset_roots_json",

    default=json.dumps({

        "CUHK-PEDES": "/data01/zh_2023/text-image_retrival/CUHK-PEDES",

        "ICFG-PEDES": "/data01/zh_2023/text-image_retrival/ICFG-PEDES",

        "RSTPReid":   "/data01/zh_2023/text-image_retrival/RSTPReid",

    })

)





    parser.add_argument(

        "--chat_json_map",

        default=json.dumps({

            "CUHK-PEDES": "/data01/zh_2023/text-image_retrival/CUHK-PEDES/caption_chat.json",

            "ICFG-PEDES": "/data01/zh_2023/text-image_retrival/ICFG-PEDES/chat_ICFG-PEDES.json",

            "RSTPReid":   "/data01/zh_2023/text-image_retrival/RSTPReid/chat_captions.json",

        })

    )



  

    parser.add_argument("--chat_dirs", default="chats,captions,chat")   #
    parser.add_argument("--chat_dir", default="chats")                  #
    parser.add_argument("--chat_exts", default=".txt,.json")            #




    parser.add_argument("--require_chat", action="store_true", default=False)


    parser.add_argument("--chat_length", type=int, default=77)
    parser.set_defaults(
        tcaw_enabled=True,
        tcaw_confidence_mode="hybrid_bc",
        tcaw_token_temperature=0.07,
        tcaw_blend_weight=0.30,
    )
    parser.set_defaults(**config_defaults)
    args = parser.parse_args()

    return args
