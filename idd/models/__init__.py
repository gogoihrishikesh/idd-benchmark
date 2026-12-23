"""Model registry.

To add a model: create idd/models/<name>.py with
    build(num_classes, pretrained) -> nn.Module   (eval mode returns full-size logits)
    loss(output, target, criterion)               (output = what the model returns in training)
    is_head(param_name) -> bool                   (which parameters get lr * head_lr_mult)
and configs/<name>.yaml with its OWN recipe.
"""
import importlib
from pathlib import Path

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def available():
    return sorted(p.stem for p in Path(__file__).parent.glob("*.py") if p.stem != "common" and not p.stem.startswith("_"))


def get(name):
    if name not in available():
        raise ValueError(f"unknown model '{name}'. Choose from {available()}")
    return importlib.import_module(f"{__name__}.{name}")
