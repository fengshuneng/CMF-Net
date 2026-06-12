import torch

from ultralytics.nn.extra_modules.prune_module import C2PSA_infer, C2PSA_v2, C3k2_infer, C3k2_v2
from ultralytics.nn.modules.block import C2PSA as ModuleC2PSA
from ultralytics.nn.modules.block import C3k, C3k2
from ultralytics.nn.modules.conv import Conv

try:
    from ultralytics.nn.extraction.c2psa_variants import C2PSA as ExtractionC2PSA
except Exception:  # pragma: no cover - optional extraction package
    ExtractionC2PSA = None

C2PSA_TYPES = (ModuleC2PSA,) if ExtractionC2PSA is None else (ModuleC2PSA, ExtractionC2PSA)


def _copy_layer_metadata(src, dst):
    """Preserve Ultralytics layer and multimodal routing attributes after module replacement."""
    for name in ("i", "f", "type", "np"):
        if hasattr(src, name):
            setattr(dst, name, getattr(src, name))
    for name in ("_mm_input_source", "_mm_layer_index", "_mm_version", "_mm_x_modality", "_mm_new_input_start", "_mm_spatial_reset"):
        if hasattr(src, name):
            setattr(dst, name, getattr(src, name))


def infer_shortcut(block):
    """Infer whether a Bottleneck-like block uses residual shortcut."""
    try:
        return block.cv1.conv.in_channels == block.cv2.conv.out_channels and getattr(block, "add", False)
    except Exception:
        return False


def _c3k2_inner_args(module):
    block = module.m[0]
    c3k = isinstance(block, C3k)
    if c3k:
        shortcut = infer_shortcut(block.m[0])
        groups = block.m[0].cv2.conv.groups
    else:
        shortcut = infer_shortcut(block)
        groups = block.cv2.conv.groups
    return c3k, groups, shortcut


def transfer_weights_split_to_merged(split_module, merged_module):
    """Transfer cv0/cv1 split weights into a merged cv1 module."""
    merged_module.cv2 = split_module.cv2
    merged_module.m = split_module.m

    state_dict = merged_module.state_dict()
    split_state = split_module.state_dict()

    merged_module.cv1 = Conv(
        c1=split_state["cv0.conv.weight"].size(1),
        c2=split_state["cv0.conv.weight"].size(0) + split_state["cv1.conv.weight"].size(0),
        k=split_module.cv1.conv.kernel_size,
        s=split_module.cv1.conv.stride,
    )
    merged_module.c1 = split_state["cv0.conv.weight"].size(0)
    merged_module.c2 = split_state["cv1.conv.weight"].size(0)

    state_dict = merged_module.state_dict()
    state_dict["cv1.conv.weight"] = torch.cat(
        (split_state["cv0.conv.weight"], split_state["cv1.conv.weight"]), dim=0
    )
    for key in ("weight", "bias", "running_mean", "running_var"):
        state_dict[f"cv1.bn.{key}"] = torch.cat((split_state[f"cv0.bn.{key}"], split_state[f"cv1.bn.{key}"]), dim=0)
    for key in state_dict:
        if not key.startswith("cv1."):
            state_dict[key] = split_state[key]
    merged_module.load_state_dict(state_dict)


def transfer_weights_merged_to_split(merged_module, split_module):
    """Transfer a standard cv1 module into cv0/cv1 split form."""
    split_module.cv2 = merged_module.cv2
    split_module.m = merged_module.m

    merged_state = merged_module.state_dict()
    split_state = split_module.state_dict()
    old_weight = merged_state["cv1.conv.weight"]
    half = old_weight.shape[0] // 2

    split_state["cv0.conv.weight"] = old_weight[:half]
    split_state["cv1.conv.weight"] = old_weight[half:]
    for key in ("weight", "bias", "running_mean", "running_var"):
        old_bn = merged_state[f"cv1.bn.{key}"]
        split_state[f"cv0.bn.{key}"] = old_bn[:half]
        split_state[f"cv1.bn.{key}"] = old_bn[half:]
    for key in merged_state:
        if not key.startswith("cv1."):
            split_state[key] = merged_state[key]
    split_module.load_state_dict(split_state)


def replace_c2f_with_c2f_v2(module):
    """Replace standard YOLO11 C3k2/C2PSA blocks with pruning-friendly split variants."""
    for name, child in module.named_children():
        if isinstance(child, C3k2):
            c3k, groups, shortcut = _c3k2_inner_args(child)
            split = C3k2_v2(
                child.cv1.conv.in_channels,
                child.cv2.conv.out_channels,
                n=len(child.m),
                c3k=c3k,
                e=child.c / child.cv2.conv.out_channels,
                g=groups,
                shortcut=shortcut,
            )
            transfer_weights_merged_to_split(child, split)
            _copy_layer_metadata(child, split)
            setattr(module, name, split)
        elif isinstance(child, C2PSA_TYPES):
            split = C2PSA_v2(
                child.cv1.conv.in_channels,
                child.cv2.conv.out_channels,
                n=len(child.m),
                e=child.c / child.cv2.conv.out_channels,
            )
            transfer_weights_merged_to_split(child, split)
            _copy_layer_metadata(child, split)
            setattr(module, name, split)
        else:
            replace_c2f_with_c2f_v2(child)


def replace_c2f_v2_with_c2f(module):
    """Replace split pruning blocks with merged inference blocks after structural pruning."""
    for name, child in module.named_children():
        if isinstance(child, C3k2_v2):
            c3k, groups, shortcut = _c3k2_inner_args(child)
            merged = C3k2_infer(
                child.cv1.conv.in_channels,
                child.cv2.conv.out_channels,
                n=len(child.m),
                c3k=c3k,
                e=child.c / child.cv2.conv.out_channels,
                g=groups,
                shortcut=shortcut,
            )
            transfer_weights_split_to_merged(child, merged)
            _copy_layer_metadata(child, merged)
            setattr(module, name, merged)
        elif isinstance(child, C2PSA_v2):
            merged = C2PSA_infer(
                child.cv1.conv.in_channels,
                child.cv2.conv.out_channels,
                n=len(child.m),
                e=child.c / child.cv2.conv.out_channels,
            )
            transfer_weights_split_to_merged(child, merged)
            _copy_layer_metadata(child, merged)
            setattr(module, name, merged)
        else:
            replace_c2f_v2_with_c2f(child)
