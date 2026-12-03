import logging
import time

import torch
try:
    from torch.utils.tensorboard import SummaryWriter
except ModuleNotFoundError:
    class SummaryWriter:
        def __init__(self, *args, **kwargs):
            pass

        def add_scalar(self, *args, **kwargs):
            pass

from utils.comm import get_rank, synchronize
from utils.meter import AverageMeter
from utils.metrics import Evaluator


def _as_float(value):
    if torch.is_tensor(value):
        return float(value.detach().cpu())
    return float(value)


TCAW_METER_KEYS = (
    "loss_tcaw",
    "alpha_tcaw_mean",
    "alpha_tcaw_std",
    "alpha_tcaw_min",
    "alpha_tcaw_max",
    "alpha_tcaw_gate_mean",
    "alpha_tcaw_gate_std",
    "alpha_tcaw_gate_min",
    "alpha_tcaw_gate_max",
    "alpha_cawl_mean",
    "alpha_cawl_std",
    "alpha_cawl_min",
    "alpha_cawl_max",
    "alpha_tri_mean",
    "alpha_tri_std",
    "alpha_tri_min",
    "alpha_tri_max",
    "alpha_cawl_weight_mean",
    "alpha_cawl_weight_std",
    "alpha_cawl_weight_min",
    "alpha_cawl_weight_max",
    "weight_cawl_mean",
    "weight_cawl_std",
    "weight_cawl_min",
    "weight_cawl_max",
    "weight_tri_mean",
    "weight_tri_std",
    "weight_tri_min",
    "weight_tri_max",
    "weight_hybrid_mean",
    "weight_hybrid_std",
    "weight_hybrid_min",
    "weight_hybrid_max",
    "token_confidence_mean",
    "token_confidence_std",
    "token_confidence_min",
    "token_confidence_max",
    "bhattacharyya_overlap_mean",
    "bhattacharyya_overlap_std",
    "bhattacharyya_overlap_min",
    "bhattacharyya_overlap_max",
    "triangular_jsd_mean",
    "triangular_jsd_std",
    "direct_indirect_cosine_mean",
    "summary_valid_tokens_mean",
    "query_valid_tokens_mean",
    "image_valid_tokens_mean",
    "tcaw_token_temperature",
    "tcaw_blend_weight",
)

SMIO_METER_KEYS = (
    "smio/modulation_mean",
    "smio/modulation_abs_mean",
    "smio/modulation_std",
    "smio/modulation_min",
    "smio/modulation_max",
    "smio/visual_norm",
    "smio/delta_norm",
    "smio/output_norm",
    "smio/delta_to_visual_ratio",
    "smio/input_output_cosine",
)

def do_train(start_epoch, args, model, train_loader, evaluator, optimizer,
             scheduler, checkpointer):

    log_period = args.log_period
    eval_period = args.eval_period
    device = "cuda"
    num_epoch = args.num_epoch
    arguments = {}
    arguments["num_epoch"] = num_epoch
    arguments["iteration"] = 0

    logger = logging.getLogger("RDE.train")
    logger.info('start training')
    meters = {
        "loss": AverageMeter(),
        "bge_loss": AverageMeter(),
        "tse_loss": AverageMeter(),
        "merge_loss": AverageMeter(),
        "ceca_main_loss": AverageMeter(),
        "loss_ceca": AverageMeter(),
        "id_loss": AverageMeter(),
        "img_acc": AverageMeter(),
        "txt_acc": AverageMeter(),
    }
    for key in TCAW_METER_KEYS:
        meters[key] = AverageMeter()
    for key in SMIO_METER_KEYS:
        meters[key] = AverageMeter()

    tb_writer = SummaryWriter(log_dir=args.output_dir)
    always_log_keys = set()
    mixer_type = str(getattr(args, "mixer_type", "bcm")).strip().lower().replace("-", "_")
    if mixer_type in {"smio", "static_low_rank", "static", "static_lowrank"}:
        always_log_keys.update(SMIO_METER_KEYS)
    if getattr(args, "tcaw_enabled", True):
        tcaw_mode = getattr(args, "tcaw_confidence_mode", "hybrid_bc")
        always_log_keys.update({
            "loss_tcaw",
            "alpha_tcaw_mean",
            "alpha_tcaw_std",
        })
        if tcaw_mode == "cawl":
            always_log_keys.update({
                "alpha_cawl_weight_mean",
                "alpha_cawl_weight_std",
            })
        elif tcaw_mode == "triangular_jsd":
            always_log_keys.update({
                "alpha_tcaw_gate_mean",
                "alpha_tcaw_gate_std",
            })
        else:
            always_log_keys.update({
                "alpha_cawl_mean",
                "alpha_tri_mean",
                "weight_hybrid_mean",
                "weight_hybrid_std",
                "bhattacharyya_overlap_mean",
                "tcaw_token_temperature",
                "tcaw_blend_weight",
            })
        if tcaw_mode != "cawl":
            always_log_keys.update({
                "token_confidence_mean",
                "token_confidence_std",
                "direct_indirect_cosine_mean",
            })
        if tcaw_mode == "triangular_jsd":
            always_log_keys.update({"triangular_jsd_mean"})
    best_top1 = 0.0
    flat_token_confidence_logs = 0
    for epoch in range(start_epoch, num_epoch + 1):
        start_time = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        for meter in meters.values():
            meter.reset()

        model.epoch = epoch
        if hasattr(model, "module"):
            model.module.epoch = epoch
        model.train()
        for n_iter, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}

            ret = model(batch)
            if "loss_total" in ret:
                total_loss = ret["loss_total"]
            else:
                total_loss = sum([v for k, v in ret.items() if "loss" in k])

            batch_size = batch['images'].shape[0]
            meters['loss'].update(total_loss.item(), batch_size)
            meters['bge_loss'].update(_as_float(ret.get('bge_loss', 0)), batch_size)
            meters['tse_loss'].update(_as_float(ret.get('tse_loss', 0)), batch_size)
            meters['merge_loss'].update(_as_float(ret.get('merge_loss', 0)), batch_size)
            meters['ceca_main_loss'].update(_as_float(ret.get('ceca_main_loss', 0)), batch_size)
            meters['loss_ceca'].update(_as_float(ret.get('loss_ceca', 0)), batch_size)
            for key in TCAW_METER_KEYS:
                meters[key].update(_as_float(ret.get(key, 0)), batch_size)
            for key in SMIO_METER_KEYS:
                if key in ret:
                    meters[key].update(_as_float(ret[key]), batch_size)
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            synchronize()

            if (n_iter + 1) % log_period == 0:
                info_str = f"Epoch[{epoch}] Iteration[{n_iter + 1}/{len(train_loader)}]"
                for k, v in meters.items():
                    if v.count > 0 and (v.avg > 0 or k in always_log_keys):
                        info_str += f", {k}: {v.avg:.4f}"
                info_str += f", Base Lr: {scheduler.get_lr()[0]:.2e}"
                logger.info(info_str)
                if (
                    getattr(args, "tcaw_enabled", True)
                    and getattr(args, "tcaw_confidence_mode", "hybrid_bc") == "triangular_jsd"
                    and "alpha_tcaw_gate_mean" in ret
                ):
                    alpha_gate_mean = _as_float(ret["alpha_tcaw_gate_mean"])
                    if alpha_gate_mean < 0.21:
                        logger.warning(
                            "TCAW effective alpha weight mean is near the CAWL lower clip: %.6f",
                            alpha_gate_mean,
                        )
                if getattr(args, "tcaw_enabled", True) and "token_confidence_std" in ret:
                    token_std = _as_float(ret["token_confidence_std"])
                    if token_std < 1e-6:
                        flat_token_confidence_logs += 1
                    else:
                        flat_token_confidence_logs = 0
                    if flat_token_confidence_logs >= 3:
                        logger.warning(
                            "TCAW token confidence std is near zero for %d logged windows.",
                            flat_token_confidence_logs,
                        )
                if (
                    getattr(args, "tcaw_enabled", True)
                    and _as_float(ret.get("triangular_jsd_has_nonfinite", 0)) > 0
                ):
                    logger.warning("TCAW JSD contains NaN or Inf values.")

        tb_writer.add_scalar('lr', scheduler.get_lr()[0], epoch)
        tb_writer.add_scalar('temperature', ret['temperature'], epoch)
        for k, v in meters.items():
            if v.count > 0 and (v.avg > 0 or k in always_log_keys):
                tb_writer.add_scalar(k, v.avg, epoch)

        scheduler.step()
        if get_rank() == 0:
            end_time = time.time()
            time_per_batch = (end_time - start_time) / (n_iter + 1)
            peak_memory_mb = (
                torch.cuda.max_memory_allocated() / (1024.0 ** 2)
                if torch.cuda.is_available()
                else 0.0
            )
            logger.info(
                "Epoch {} done. Time per batch: {:.3f}[s] Speed: {:.1f}[samples/s] "
                "Peak GPU memory: {:.1f}[MB]"
                .format(epoch, time_per_batch,
                        train_loader.batch_size / time_per_batch,
                        peak_memory_mb))
        if epoch % eval_period == 0:
            if get_rank() == 0:
                logger.info("Validation Results - Epoch: {}".format(epoch))
                if args.distributed:
                    top1 = evaluator.eval(model.module.eval())
                else:
                    top1 = evaluator.eval(model.eval())

                torch.cuda.empty_cache()
                if best_top1 < top1:
                    best_top1 = top1
                    arguments["epoch"] = epoch
                    checkpointer.save("best", **arguments)

    if get_rank() == 0:
        logger.info(f"best R1: {best_top1} at epoch {arguments['epoch']}")

    arguments["epoch"] = epoch
    checkpointer.save("last", **arguments)


def do_inference(model, test_img_loader, test_txt_loader):

    logger = logging.getLogger("RDE.test")
    logger.info("Enter inferencing")

    evaluator = Evaluator(test_img_loader, test_txt_loader)
    top1 = evaluator.eval(model.eval())
