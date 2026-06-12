"""Check that the prior-guided LMSF model builds with PriorGuidedStem as its first layer."""

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from ultralytics import YOLO


MODEL = ROOT / "ultralytics/cfg/models/11/lmsf_prior_guided.yaml"


def parse_args():
    parser = argparse.ArgumentParser(description="Check that a model uses PriorGuidedStem as its first layer.")
    parser.add_argument("--model", default=str(MODEL))
    return parser.parse_args()


def main():
    args = parse_args()
    model = YOLO(args.model)
    net = model.model
    first_layer = net.model[0]

    print("Model:", args.model)
    print("First layer:", first_layer)
    print("First layer type:", type(first_layer).__name__)
    print("YAML channels:", net.yaml.get("channels"), net.yaml.get("ch"))
    net.info(verbose=True)

    if type(first_layer).__name__ != "PriorGuidedStem":
        raise RuntimeError(f"Expected first layer PriorGuidedStem, got {type(first_layer).__name__}")

    alpha = torch.sigmoid(first_layer.alpha_logit).item()
    print("PriorGuidedStem alpha:", alpha)
    print("alpha_logit.requires_grad:", first_layer.alpha_logit.requires_grad)

    if not first_layer.alpha_logit.requires_grad:
        raise RuntimeError("alpha_logit should be learnable, but requires_grad=False")


if __name__ == "__main__":
    main()
