import argparse
import copy
import warnings
from pathlib import Path

import yaml

from ultralytics.models.yolo.multimodal.compress import MultiModalDetectionCompressor, MultiModalDetectionFinetune


warnings.filterwarnings("ignore")


ROOT = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description="Prune a YOLOMM detect model with standard C3k2/C2PSA blocks.")
    parser.add_argument("--model", required=True, help="Path to a YOLOMM .pt checkpoint or model yaml.")
    parser.add_argument("--data", required=True, help="Path to multimodal data yaml.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=100, help="Finetune epochs after pruning.")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--project", default=str(ROOT / "runs/prune"))
    parser.add_argument("--name", default="yolomm-prune")
    parser.add_argument("--model-scale", default=None, help="YAML scale key, e.g. n/s/m/l/x.")
    parser.add_argument("--optimizer", default="SGD")
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    parser.add_argument("--momentum", type=float, default=0.937)
    parser.add_argument("--close-mosaic", type=int, default=10)
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--exist-ok", action="store_true")
    parser.add_argument("--no-finetune", action="store_true", help="Only produce prune.pt; skip finetuning.")

    parser.add_argument("--prune-method", default="lamp", choices=("random", "l1", "lamp", "group_norm", "group_taylor", "group_hessian"))
    parser.add_argument("--global-pruning", action="store_true")
    parser.add_argument("--speed-up", type=float, default=1.5)
    parser.add_argument("--max-sparsity", type=float, default=1.0)
    parser.add_argument("--iterative-steps", type=int, default=200)
    parser.add_argument("--prune-calib-batches", type=int, default=10)
    parser.add_argument("--sl-hyp", default=None, help="Optional yaml with training hyperparameters to merge into overrides.")
    return parser.parse_args()


def _base_overrides(args):
    overrides = {
        "model": args.model,
        "data": args.data,
        "imgsz": args.imgsz,
        "epochs": args.epochs,
        "batch": args.batch,
        "workers": args.workers,
        "device": args.device,
        "project": args.project,
        "name": args.name,
        "model_scale": args.model_scale,
        "optimizer": args.optimizer,
        "lr0": args.lr0,
        "weight_decay": args.weight_decay,
        "momentum": args.momentum,
        "close_mosaic": args.close_mosaic,
        "cache": args.cache,
        "exist_ok": args.exist_ok,
        "amp": False,
        "mm_rgb_albu_enable": False,
        "mm_x_non_geo_enable": False,
        "prune_method": args.prune_method,
        "global_pruning": args.global_pruning,
        "speed_up": args.speed_up,
        "max_sparsity": args.max_sparsity,
        "iterative_steps": args.iterative_steps,
        "prune_calib_batches": args.prune_calib_batches,
    }
    if args.sl_hyp:
        with open(args.sl_hyp, errors="ignore") as f:
            hyp = yaml.safe_load(f) or {}
        overrides.update(hyp)
    return overrides


def compress(overrides):
    prune_overrides = copy.deepcopy(overrides)
    prune_overrides["name"] = f"{prune_overrides['name']}-prune"
    prune_overrides["patience"] = 0
    compressor = MultiModalDetectionCompressor(overrides=prune_overrides)
    return compressor.compress()


def finetune(overrides, prune_model_path):
    finetune_overrides = copy.deepcopy(overrides)
    finetune_overrides["model"] = prune_model_path
    finetune_overrides["name"] = f"{finetune_overrides['name']}-finetune"
    trainer = MultiModalDetectionFinetune(overrides=finetune_overrides)
    trainer.train()


if __name__ == "__main__":
    cli_args = parse_args()
    base = _base_overrides(cli_args)
    pruned = compress(base)
    if not cli_args.no_finetune:
        finetune(base, pruned)
