import argparse
import os
import os.path as op

import torch

from datasets import build_dataloader
from model import build_model
from processor.processor import do_inference
from utils.checkpoint import Checkpointer
from utils.iotools import load_train_configs
from utils.logger import setup_logger


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RDE/CECA checkpoint evaluation")
    parser.add_argument("--config_file", required=True, help="Path to the run configs.yaml saved by train.py")
    parser.add_argument("--output_dir", default="", help="Run directory containing checkpoints")
    parser.add_argument("--checkpoint", default="best.pth", help="Comma-separated checkpoint filenames")
    args_cli = parser.parse_args()

    args = load_train_configs(args_cli.config_file)
    args.training = False
    if args_cli.output_dir:
        args.output_dir = args_cli.output_dir

    logger = setup_logger("RDE", save_dir=args.output_dir, if_train=args.training)
    logger.info(args)

    test_img_loader, test_txt_loader, num_classes = build_dataloader(args)
    for checkpoint_name in [name.strip() for name in args_cli.checkpoint.split(",") if name.strip()]:
        checkpoint_path = op.join(args.output_dir, checkpoint_name)
        if not os.path.exists(checkpoint_path):
            logger.warning("Checkpoint not found: %s", checkpoint_path)
            continue
        model = build_model(args, num_classes)
        checkpointer = Checkpointer(model)
        checkpointer.load(f=checkpoint_path)
        model = model.cuda() if torch.cuda.is_available() else model.float()
        do_inference(model, test_img_loader, test_txt_loader)
