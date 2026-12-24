"""SegNeXt-T: MSCAN-T backbone and LightHam head, both MMSegmentation's files (pinned commit).
ImageNet weights: MMSegmentation's converted mscan_t file, downloaded automatically."""
import glob

import torch
import torch.nn as nn
from torchvision.ops import StochasticDepth

from ._mm import ConvModule, build_activation_layer, build_norm_layer, load_official, resize
from .common import get_repo, load_matching, upsample, standard_loss as loss

COMMIT = "b040e147adfa027bbc071b624bedf0ae84dfc922"
URL = "https://download.openmmlab.com/mmsegmentation/v0.5/pretrain/segnext/mscan_t_20230227-119e8c9f.pth"


class DropPath(StochasticDepth):
    def __init__(self, p):
        super().__init__(p, "row")


def _init(fn):
    def apply(module, *args, bias=0.0, **kwargs):
        fn(module.weight, *args, **kwargs)
        if getattr(module, "bias", None) is not None:
            nn.init.constant_(module.bias, bias)
    return apply


class BaseDecodeHead(nn.Module):
    """The parts of MMSegmentation's BaseDecodeHead that LightHamHead uses."""
    def __init__(self, in_channels, channels, num_classes, in_index, input_transform, norm_cfg,
                 dropout_ratio=0.1, act_cfg=dict(type="ReLU"), conv_cfg=None, align_corners=False):
        super().__init__()
        self.in_channels, self.channels, self.in_index = in_channels, channels, in_index
        self.norm_cfg, self.act_cfg, self.conv_cfg = norm_cfg, act_cfg, conv_cfg
        self.align_corners = align_corners
        self.dropout = nn.Dropout2d(dropout_ratio)
        self.conv_seg = nn.Conv2d(channels, num_classes, 1)
        nn.init.normal_(self.conv_seg.weight, 0, 0.01)
        nn.init.zeros_(self.conv_seg.bias)

    def _transform_inputs(self, inputs):
        return [inputs[i] for i in self.in_index]

    def cls_seg(self, x):
        return self.conv_seg(self.dropout(x))


class FullPrecision(nn.Module):
    """Runs the matrix decomposition in float32: it is unstable in mixed precision."""
    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            return self.inner(x.float())


def _load(repo):
    models = repo / "mmseg/models"
    layers = dict(ConvModule=ConvModule, build_norm_layer=build_norm_layer, build_activation_layer=build_activation_layer)

    def module(**names):
        m = type(torch)("stub")
        m.__path__ = []
        m.__dict__.update(names)
        return m

    extra = {"mmcv.cnn": module(**layers), "mmcv.cnn.bricks": module(DropPath=DropPath),
             "mmengine.device": module(get_device=lambda: "cpu"),
             "mmengine.model.weight_init": module(constant_init=_init(lambda w, val: nn.init.constant_(w, val)),
                                                  normal_init=_init(lambda w, mean=0, std=1: nn.init.normal_(w, mean, std)),
                                                  trunc_normal_init=_init(nn.init.trunc_normal_)),
             "mmseg.models.utils": module(resize=resize),
             "mmseg.models.decode_heads": module(),
             "mmseg.models.decode_heads.decode_head": module(BaseDecodeHead=BaseDecodeHead)}
    backbone = load_official(models / "backbones/mscan.py", "mmseg.models.backbones.mscan", extra)
    head = load_official(models / "decode_heads/ham_head.py", "mmseg.models.decode_heads.ham_head", extra)
    return backbone, head


class SegNeXtT(nn.Module):
    def __init__(self, num_classes=26, pretrained=True):
        super().__init__()
        backbone, head = _load(get_repo("mmsegmentation", "https://github.com/open-mmlab/mmsegmentation", COMMIT))
        self.backbone = backbone.MSCAN(embed_dims=[32, 64, 160, 256], mlp_ratios=[8, 8, 4, 4], depths=[3, 3, 5, 2],
                                       drop_path_rate=0.1, norm_cfg=dict(type="BN"))
        self.backbone.init_cfg = None
        self.backbone.init_weights()
        self.decode_head = head.LightHamHead(
            in_channels=[64, 160, 256], in_index=[1, 2, 3], channels=256, ham_channels=256, dropout_ratio=0.1,
            num_classes=num_classes, norm_cfg=dict(type="GN", num_groups=32),
            ham_kwargs=dict(MD_S=1, MD_R=16, train_steps=6, eval_steps=7, inv_t=100, rand_init=True))
        self.decode_head.hamburger.ham = FullPrecision(self.decode_head.hamburger.ham)
        if pretrained:
            load_matching(self.backbone, _weights(), "SegNeXt-T")

    def forward(self, x):
        return upsample(self.decode_head(self.backbone(x)), x)


def _weights():
    found = glob.glob("/kaggle/input/**/mscan_t*.pth", recursive=True)
    if found:
        return found[0]
    from pathlib import Path
    path = Path(torch.hub.get_dir()) / "checkpoints" / URL.rsplit("/", 1)[1]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(URL, str(path))
    return str(path)


def build(num_classes, pretrained):
    return SegNeXtT(num_classes, pretrained)


def is_head(name):
    return "decode_head" in name
