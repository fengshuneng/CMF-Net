import os
import sys
from copy import deepcopy
from functools import partial
from pathlib import Path

import torch
import torch.nn as nn

try:
    import torch_pruning as tp
except Exception:  # pragma: no cover - optional dependency
    tp = None

try:
    from thop import clever_format, profile
except Exception:  # pragma: no cover - optional dependency
    clever_format = None
    profile = None

from ultralytics.models.yolo.multimodal.c2f_transfer import replace_c2f_v2_with_c2f, replace_c2f_with_c2f_v2
from ultralytics.models.yolo.multimodal.train import MultiModalDetectionTrainer
from ultralytics.nn.modules import Detect
from ultralytics.nn.modules.block import AAttn, C3k2, PSABlock as ModulePSABlock
from ultralytics.utils import DEFAULT_CFG, LOCAL_RANK, LOGGER, RANK, colorstr
from ultralytics.utils.checks import check_imgsz
from ultralytics.utils.patches import torch_load
from ultralytics.utils.torch_utils import EarlyStopping, ModelEMA, de_parallel

try:
    from ultralytics.nn.extraction.c2psa_base import PSABlock as ExtractionPSABlock
except Exception:  # pragma: no cover - optional extraction package
    ExtractionPSABlock = None

PSABLOCK_TYPES = (ModulePSABlock,) if ExtractionPSABlock is None else (ModulePSABlock, ExtractionPSABlock)


class HiddenPrints:
    """Temporarily silence stdout for noisy FLOPs profilers."""

    def __enter__(self):
        self._stdout = sys.stdout
        sys.stdout = open(os.devnull, "w")

    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout.close()
        sys.stdout = self._stdout


def _require_pruning():
    if tp is None:
        raise ImportError(
            "torch_pruning is required for YOLOMM pruning. Install it with "
            "`python3 -m pip install torch-pruning` or `python3 -m pip install -e '.[prune]'`."
        )


def _pruning_forward(model, example_inputs):
    """Trace YOLO Detect in training mode so torch-pruning sees raw head feature maps."""
    was_training = model.training
    model.train()
    try:
        return model(example_inputs)
    finally:
        model.train(was_training)


def _get_pruner(args, model, example_inputs):
    _require_pruning()
    if args.prune_method == "random":
        imp = tp.importance.RandomImportance()
        pruner_entry = partial(tp.pruner.MagnitudePruner, global_pruning=args.global_pruning)
    elif args.prune_method == "l1":
        imp = tp.importance.MagnitudeImportance(p=1)
        pruner_entry = partial(tp.pruner.MagnitudePruner, global_pruning=args.global_pruning)
    elif args.prune_method == "lamp":
        imp = tp.importance.LAMPImportance(p=2)
        pruner_entry = partial(tp.pruner.MagnitudePruner, global_pruning=args.global_pruning)
    elif args.prune_method == "group_norm":
        imp = tp.importance.GroupNormImportance(p=2)
        pruner_entry = partial(tp.pruner.GroupNormPruner, global_pruning=args.global_pruning)
    elif args.prune_method == "group_taylor":
        imp = tp.importance.TaylorImportance(group_reduction="mean")
        pruner_entry = partial(tp.pruner.MagnitudePruner, global_pruning=args.global_pruning)
    elif args.prune_method == "group_hessian":
        imp = tp.importance.HessianImportance(group_reduction="mean")
        pruner_entry = partial(tp.pruner.MagnitudePruner, global_pruning=args.global_pruning)
    else:
        raise NotImplementedError(
            f"Unsupported prune_method={args.prune_method!r}. "
            "The YOLOMM adapter currently supports random/l1/lamp/group_norm/group_taylor/group_hessian."
        )

    ignored_layers = []
    # for yolo11n-mm-early.yaml/yolo11n-mm-mid.yaml, same standard Detect head layout as yolo11n.yaml.
    for _, module in model.named_modules():
        if isinstance(module, Detect):
            ignored_layers.append(module.cv2[0][2])
            ignored_layers.append(module.cv2[1][2])
            ignored_layers.append(module.cv2[2][2])
            ignored_layers.append(module.cv3[0][2])
            ignored_layers.append(module.cv3[1][2])
            ignored_layers.append(module.cv3[2][2])
            ignored_layers.append(module.dfl)
        if isinstance(module, PSABLOCK_TYPES):
            ignored_layers.append(module.attn)
        if isinstance(module, AAttn):
            ignored_layers.append(module)

    LOGGER.info(f"YOLOMM prune ignored layers: {len(ignored_layers)}")
    LOGGER.info("YOLOMM prune: building torch-pruning dependency graph...")
    return imp, pruner_entry(
        model,
        example_inputs,
        importance=imp,
        iterative_steps=args.iterative_steps,
        pruning_ratio=1.0,
        max_pruning_ratio=args.max_sparsity,
        ignored_layers=ignored_layers,
        round_to=None,
        root_module_types=[nn.Conv2d, nn.Linear],
        forward_fn=_pruning_forward,
    )


class MultiModalDetectionCompressor(MultiModalDetectionTrainer):
    """
    Minimal structural pruning flow for YOLOMM detection models.

    Scope is intentionally narrow: detect task, standard Detect head, standard C3k2/C2PSA blocks,
    and the yolo11n-mm-early/yolo11n-mm-mid style router layouts.
    """

    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None):
        overrides = overrides or {}
        overrides["task"] = "detect"
        super().__init__(cfg=cfg, overrides=overrides, _callbacks=_callbacks)

    def _check_supported_model(self):
        head = self.model.model[-1] if hasattr(self.model, "model") else None
        if not isinstance(head, Detect):
            raise NotImplementedError(
                f"YOLOMM pruning currently supports the standard Detect head only, got {type(head).__name__}."
            )

        unsupported = []
        blocked_names = {
            "Detect_LSCD",
            "Detect_RSCD",
            "Detect_TADDH",
            "Detect_SEAM",
            "Detect_Efficient",
            "FeatureFusion",
            "FCM",
            "FCMFeatureFusion",
            "CrossTransformerFusion",
            "MultiHeadCrossAttention",
            "MCFGatedFusion",
            "FusionConvMSAA",
        }
        for module in self.model.modules():
            name = type(module).__name__
            if name in blocked_names or (name.startswith("C3k2_") and not isinstance(module, C3k2)):
                unsupported.append(name)
            if name.startswith("C2PSA_"):
                unsupported.append(name)
        if unsupported:
            sample = ", ".join(sorted(set(unsupported))[:12])
            raise NotImplementedError(f"Unsupported modules for the first YOLOMM pruning pass: {sample}")

    def _example_inputs(self):
        xch = int(self.data.get("Xch", 3))
        channels = 3 if self.modality else 3 + xch
        if isinstance(self.args.imgsz, int):
            h = w = self.args.imgsz
        elif isinstance(self.args.imgsz, (list, tuple)) and len(self.args.imgsz) == 2:
            h, w = self.args.imgsz
        else:
            raise TypeError(f"Unsupported imgsz type for pruning: {self.args.imgsz!r}")
        return torch.randn((1, channels, h, w), device=self.device)

    def _count_ops_and_params(self, model, example_inputs):
        with HiddenPrints():
            try:
                flops, params = tp.utils.count_ops_and_params(model, example_inputs)
            except Exception:
                if profile is None:
                    raise
                flops, params = profile(model, [example_inputs])
        return flops * 2.0, params

    def _format_ops(self, flops, params):
        if clever_format is None:
            return f"{flops:.3g}", f"{params:.3g}"
        return clever_format([flops, params], "%.3f")

    def remove_all_hooks(self, model):
        for module in model.modules():
            if hasattr(module, "_forward_hooks"):
                module._forward_hooks.clear()
            if hasattr(module, "_forward_pre_hooks"):
                module._forward_pre_hooks.clear()
            if hasattr(module, "_backward_hooks"):
                module._backward_hooks.clear()

    def validate_prune(self):
        self.ema.ema = deepcopy(self.model)
        self.remove_all_hooks(self.ema.ema)
        metrics = self.validator(self)
        self.ema.ema = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return metrics

    def model_prune(self, importance, pruner, example_inputs):
        n_batches = max(int(getattr(self.args, "prune_calib_batches", 10)), 1)
        base_model = deepcopy(self.model)
        LOGGER.info("YOLOMM prune: counting baseline FLOPs/params...")
        ori_flops, ori_params = self._count_ops_and_params(base_model, example_inputs)
        ori_flops_f, ori_params_f = self._format_ops(ori_flops, ori_params)
        LOGGER.info(f"YOLOMM prune baseline: flops={ori_flops_f}, params={ori_params_f}")
        LOGGER.info("YOLOMM prune: running baseline validation...")
        ori_result = self.validate_prune()
        ori_map50 = float(ori_result.get("metrics/mAP50(B)", 0.0))
        ori_map = float(ori_result.get("metrics/mAP50-95(B)", 0.0))

        iter_idx, prune_flops, prune_params, speed_up = 0, ori_flops, ori_params, 1.0
        LOGGER.info("begin YOLOMM pruning...")
        while speed_up < self.args.speed_up:
            self.model.train()
            if isinstance(importance, tp.importance.HessianImportance):
                self.remove_all_hooks(self.model)
                for k, batch in enumerate(self.train_loader):
                    if k >= n_batches:
                        break
                    batch = self.preprocess_batch(batch)
                    loss = self.model(batch)[0].sum()
                    importance.zero_grad()
                    self.model.zero_grad()
                    loss.backward(retain_graph=True)
                    importance.accumulate_grad(self.model)
            elif isinstance(importance, tp.importance.TaylorImportance):
                self.remove_all_hooks(self.model)
                for k, batch in enumerate(self.train_loader):
                    if k >= n_batches:
                        break
                    batch = self.preprocess_batch(batch)
                    loss = self.model(batch)[0].sum()
                    self.model.zero_grad()
                    loss.backward()

            iter_idx += 1
            pruner.step(interactive=False)
            prune_result = self.validate_prune()
            prune_map50 = float(prune_result.get("metrics/mAP50(B)", 0.0))
            prune_map = float(prune_result.get("metrics/mAP50-95(B)", 0.0))
            prune_flops, prune_params = self._count_ops_and_params(self.model, example_inputs)
            prune_flops_f, prune_params_f = self._format_ops(prune_flops, prune_params)
            speed_up = ori_flops / prune_flops
            LOGGER.info(
                "pruning... "
                f"iter:{iter_idx} flops:{ori_flops_f}=>{prune_flops_f}({prune_flops / ori_flops * 100:.2f}%) "
                f"params:{ori_params_f}=>{prune_params_f}({prune_params / ori_params * 100:.2f}%) "
                f"mAP50:{ori_map50:.3f}=>{prune_map50:.3f}({prune_map50 - ori_map50:.3f}) "
                f"mAP50-95:{ori_map:.3f}=>{prune_map:.3f}({prune_map - ori_map:.3f}) "
                f"SpeedUp:{speed_up:.2f}"
            )
            if pruner.current_step == pruner.iterative_steps:
                break

        if isinstance(importance, tp.importance.HessianImportance):
            importance.zero_grad()
        self.model.zero_grad()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        LOGGER.info("YOLOMM pruning done.")
        LOGGER.info(f"model flops:{ori_flops_f} => {prune_flops_f} SpeedUp:{ori_flops / prune_flops:.2f}")
        LOGGER.info(f"model params:{ori_params_f} => {prune_params_f}")

    def compress(self):
        _require_pruning()
        if isinstance(self.args.device, str) and len(self.args.device):
            world_size = len(self.args.device.split(","))
        elif isinstance(self.args.device, (tuple, list)):
            world_size = len(self.args.device)
        elif self.args.device in {"cpu", "mps"}:
            world_size = 0
        elif torch.cuda.is_available():
            world_size = 1
        else:
            world_size = 0
        if world_size > 1:
            raise NotImplementedError("YOLOMM pruning adapter currently supports single-process pruning only.")

        self.setup_model()
        self._check_supported_model()
        replace_c2f_with_c2f_v2(self.model)
        self.model = self.model.to(self.device)
        self.set_model_attributes()

        if RANK in {-1, 0}:
            torch.save({"model": deepcopy(self.model).half(), "ema": None}, self.wdir / "model_prune_graph.pt")

        self.args.amp = False
        self.amp = False
        gs = max(int(self.model.stride.max() if hasattr(self.model, "stride") else 32), 32)
        self.args.imgsz = check_imgsz(self.args.imgsz, stride=gs, floor=gs, max_dim=1)
        self.stride = gs

        batch_size = self.batch_size // max(world_size, 1)
        self.train_loader = self.get_dataloader(self.data["train"], batch_size=batch_size, rank=LOCAL_RANK, mode="train")
        if RANK in {-1, 0}:
            self.test_loader = self.get_dataloader(
                self.data.get("val") or self.data.get("test"),
                batch_size=batch_size * 2,
                rank=-1,
                mode="val",
            )
            self.validator = self.get_validator()
            metric_keys = self.validator.metrics.keys + self.label_loss_items(prefix="val")
            self.metrics = dict(zip(metric_keys, [0] * len(metric_keys)))
            self.ema = ModelEMA(self.model)

        example_inputs = self._example_inputs()
        batch_data = self.preprocess_batch(next(iter(self.train_loader)))
        _, self.loss_items = self.model(batch_data)
        self.stopper = EarlyStopping(patience=0)

        importance, pruner = _get_pruner(self.args, self.model, example_inputs)
        if not hasattr(self, "epoch"):
            self.epoch, self.epochs = 0, 1
        self.ema.ema = None
        self.model_prune(importance, pruner, example_inputs)

        split_path = self.wdir / "prune_split.pt"
        torch.save({"model": deepcopy(de_parallel(self.model)).half(), "ema": None}, split_path)

        replace_c2f_v2_with_c2f(self.model)
        self.remove_all_hooks(self.model)
        prune_path = self.wdir / "prune.pt"
        torch.save({"model": deepcopy(de_parallel(self.model)).half(), "ema": None}, prune_path)
        LOGGER.info(colorstr(f"YOLOMM pruned model saved: {prune_path}"))
        return str(prune_path)


class MultiModalDetectionFinetune(MultiModalDetectionTrainer):
    """Finetune a pruned YOLOMM detect checkpoint."""

    def get_model(self, cfg=None, weights=None, verbose=True):
        ckpt = torch_load(self.args.model, map_location=self.device)
        model = ckpt["ema" if isinstance(ckpt, dict) and ckpt.get("ema") else "model"] if isinstance(ckpt, dict) else ckpt
        model = model.float()
        for p in model.parameters():
            p.requires_grad_(True)
        if hasattr(model, "multimodal_router") and model.multimodal_router:
            model.multimodal_router.update_dataset_config(self.data)
        if hasattr(model, "mm_router") and model.mm_router:
            model.mm_router.update_dataset_config(self.data)
            if self.modality:
                model.mm_router.set_runtime_params(
                    self.modality,
                    strategy=getattr(self.args, "ablation_strategy", None),
                    seed=getattr(self.args, "seed", None),
                )
        if verbose and RANK in {-1, 0}:
            LOGGER.info(colorstr("pruned YOLOMM model info:"))
            model.info()
        return model

    def setup_model(self):
        if isinstance(self.model, torch.nn.Module):
            return
        self.model = self.get_model(verbose=RANK == -1)
        return None
