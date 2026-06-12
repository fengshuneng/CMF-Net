"""Run a dummy forward pass through the prior-guided LMSF model."""

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from ultralytics import YOLO


DEFAULT_MODEL = ROOT / "ultralytics/cfg/models/11/lmsf_prior_guided.yaml"


def parse_args():
    parser = argparse.ArgumentParser(description="Check PriorGuidedStem forward with a 4-channel dummy tensor.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    model = YOLO(args.model)
    net = model.model.to(args.device).eval()

    x = torch.randn(args.batch, 4, args.imgsz, args.imgsz, device=args.device)
    with torch.no_grad():
        _ = net(x)

    first_layer = net.model[0]
    alpha = torch.sigmoid(first_layer.alpha_logit).item()
    print("Forward success.")
    print("Input shape:", tuple(x.shape))
    print("First layer:", type(first_layer).__name__)
    print("PriorGuidedStem alpha:", alpha)
    print("alpha_logit.requires_grad:", first_layer.alpha_logit.requires_grad)


if __name__ == "__main__":
    main()
