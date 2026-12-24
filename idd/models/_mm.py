"""Just enough of mmcv / mmengine / mmseg to import single files from official OpenMMLab-based repos.
Installing the real packages on Kaggle is slow and often breaks."""
import sys, types
from contextlib import contextmanager

import torch.nn as nn
import torch.nn.functional as F

from .common import load_py


def build_norm_layer(cfg, num_features):
    if cfg["type"] == "GN":
        return "gn", nn.GroupNorm(cfg["num_groups"], num_features)
    return "bn", nn.BatchNorm2d(num_features, eps=cfg.get("eps", 1e-5), momentum=cfg.get("momentum", 0.1))


def build_activation_layer(cfg):
    if cfg["type"] == "GELU":
        return nn.GELU()
    kinds = {"ReLU": nn.ReLU, "ReLU6": nn.ReLU6}
    return kinds[cfg["type"]](inplace=cfg.get("inplace", True))


class ConvModule(nn.Module):
    """conv / norm / act in the given order, with the same attribute names as mmcv (.conv .bn .activate)."""
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1,
                 bias="auto", norm_cfg=None, act_cfg=dict(type="ReLU"), order=("conv", "norm", "act"),
                 conv_cfg=None):
        super().__init__()
        self.order = order
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups,
                              bias=(norm_cfg is None) if bias == "auto" else bias)
        self.with_norm, self.with_act = norm_cfg is not None, act_cfg is not None
        if self.with_norm:
            n = out_channels if order.index("norm") > order.index("conv") else in_channels
            self.bn = build_norm_layer(norm_cfg, n)[1]
        if self.with_act:
            self.activate = build_activation_layer(act_cfg)

    def forward(self, x):
        for step in self.order:
            if step == "conv":
                x = self.conv(x)
            elif step == "norm" and self.with_norm:
                x = self.bn(x)
            elif step == "act" and self.with_act:
                x = self.activate(x)
        return x


class _Registry:
    def register_module(self, *a, **k):
        return lambda cls: cls


class BaseModule(nn.Module):
    def __init__(self, init_cfg=None):
        super().__init__()


def resize(input, size=None, scale_factor=None, mode="nearest", align_corners=None, warning=False):
    return F.interpolate(input, size, scale_factor, mode, align_corners)


@contextmanager
def stubs(extra=None):
    """Temporarily provide the OpenMMLab module names used by the official files."""
    def module(**names):
        m = types.ModuleType("stub")
        m.__path__ = []
        m.__dict__.update(names)
        return m

    layers = dict(ConvModule=ConvModule, build_norm_layer=build_norm_layer,
                  build_activation_layer=build_activation_layer)
    mods = {"mmcv": module(), "mmcv.cnn": module(**layers), "mmcv.runner": module(_load_checkpoint=None, BaseModule=BaseModule),
            "mmengine": module(), "mmengine.model": module(BaseModule=BaseModule, ModuleList=nn.ModuleList,
                                                           Sequential=nn.Sequential),
            "mmengine.model.utils": module(_BatchNormXd=nn.modules.batchnorm._BatchNorm),
            "mmseg": module(), "mmseg.utils": module(OptConfigType=dict, get_root_logger=None),
            "mmseg.registry": module(MODELS=_Registry()), "mmseg.models": module(),
            "mmseg.models.utils": module(resize=resize, RPPM=None, PAPPM=None, DAPPM=None,
                                         BasicBlock=None, Bottleneck=None),
            "sfpkg": module(), "sfpkg.builder": module(BACKBONES=_Registry()), "sfpkg.backbones": module()}
    mods.update(extra or {})
    before = {k: sys.modules.get(k) for k in mods}
    sys.modules.update(mods)
    try:
        yield sys.modules
    finally:
        for k, v in before.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def load_official(path, name, extra=None):
    with stubs(extra):
        return load_py(path, name)
