"""Run a dummy forward pass through the prior-guided V2 model."""

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from ultralytics import YOLO


DEFAULT_MODEL = ROOT / "ultralytics/cfg/models/11/yolo11_prior_guided_v2.yaml"


def parse_args():
    parser = argparse.ArgumentParser(description="Check PriorGuidedStemV2 forward with a 4-channel dummy tensor.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    model = YOLO(args.model)
    net = model.model.to(args.device).eval()
    first_layer = net.model[0]

    x = torch.randn(args.batch, 4, args.imgsz, args.imgsz, device=args.device)
    with torch.no_grad():
        _ = net(x)

        rgb = x[:, :3]
        prior = x[:, 3:4]
        f_h = first_layer.prior_stem(prior)
        a_h = torch.sigmoid(f_h)
        gate = 1.0 + first_layer.gamma * (2.0 * a_h - 1.0)
        rgb_out = first_layer.rgb_stem(rgb)
        stem_out = first_layer(x)
        max_abs_diff = (stem_out - rgb_out).abs().max().item()

    print("Forward success.")
    print("Input shape:", tuple(x.shape))
    print("First layer:", type(first_layer).__name__)
    print("gamma:", first_layer.gamma.item())
    print("gamma requires_grad:", first_layer.gamma.requires_grad)
    print("a_h mean:", a_h.mean().item())
    print("gate mean:", gate.mean().item())
    print("gate min:", gate.min().item())
    print("gate max:", gate.max().item())
    print("max |stem_out - rgb_stem(rgb)|:", max_abs_diff)

    if type(first_layer).__name__ != "PriorGuidedStemV2":
        raise RuntimeError(f"Expected first layer PriorGuidedStemV2, got {type(first_layer).__name__}")
    if not torch.allclose(gate, torch.ones_like(gate)):
        raise RuntimeError("Initial V2 gate should be exactly 1 because gamma initializes to 0.")
    if max_abs_diff > 1e-6:
        raise RuntimeError("Initial V2 stem output should match rgb_stem(rgb) when gamma=0.")


if __name__ == "__main__":
    main()
