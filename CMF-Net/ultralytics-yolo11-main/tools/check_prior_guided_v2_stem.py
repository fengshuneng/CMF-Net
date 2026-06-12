"""Check that the prior-guided V2 model builds with zero-centered gating."""

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from ultralytics import YOLO


MODEL = ROOT / "ultralytics/cfg/models/11/yolo11_prior_guided_v2.yaml"


def parse_args():
    parser = argparse.ArgumentParser(description="Check that a model uses PriorGuidedStemV2 as its first layer.")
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

    if type(first_layer).__name__ != "PriorGuidedStemV2":
        raise RuntimeError(f"Expected first layer PriorGuidedStemV2, got {type(first_layer).__name__}")

    print("gamma:", first_layer.gamma.item())
    print("gamma requires_grad:", first_layer.gamma.requires_grad)

    last_bn = first_layer.prior_stem[-1]
    print("last BN weight mean:", last_bn.weight.detach().mean().item())
    print("last BN bias mean:", last_bn.bias.detach().mean().item())

    if first_layer.gamma.item() != 0.0:
        raise RuntimeError("PriorGuidedStemV2 gamma should initialize to 0.")
    if not first_layer.gamma.requires_grad:
        raise RuntimeError("PriorGuidedStemV2 gamma should be learnable, but requires_grad=False.")
    if not torch.allclose(last_bn.weight.detach(), torch.zeros_like(last_bn.weight)):
        raise RuntimeError("PriorGuidedStemV2 last BatchNorm weight should initialize to 0.")
    if not torch.allclose(last_bn.bias.detach(), torch.zeros_like(last_bn.bias)):
        raise RuntimeError("PriorGuidedStemV2 last BatchNorm bias should initialize to 0.")


if __name__ == "__main__":
    main()
