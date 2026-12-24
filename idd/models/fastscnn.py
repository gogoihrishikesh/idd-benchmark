"""Fast-SCNN: MMSegmentation's backbone (pinned commit) with its heads. Trained from scratch.
The layers it borrows from mmcv / mmseg are copied below."""
import torch
import torch.nn as nn

from ._mm import ConvModule, load_official, resize
from .common import get_repo, upsample

COMMIT = "b040e147adfa027bbc071b624bedf0ae84dfc922"
BN = dict(type="BN")
RELU = dict(type="ReLU")


class DepthwiseSeparableConvModule(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, norm_cfg=BN, dw_act_cfg=None):
        super().__init__()
        self.depthwise_conv = ConvModule(in_channels, in_channels, kernel_size, stride, padding, groups=in_channels,
                                         norm_cfg=norm_cfg, act_cfg=dw_act_cfg or RELU)
        self.pointwise_conv = ConvModule(in_channels, out_channels, 1, norm_cfg=norm_cfg, act_cfg=RELU)

    def forward(self, x):
        return self.pointwise_conv(self.depthwise_conv(x))


class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio, norm_cfg=BN, act_cfg=RELU):
        super().__init__()
        hidden = int(round(in_channels * expand_ratio))
        self.residual = stride == 1 and in_channels == out_channels
        self.conv = nn.Sequential(
            ConvModule(in_channels, hidden, 1, norm_cfg=norm_cfg, act_cfg=act_cfg),
            ConvModule(hidden, hidden, 3, stride, 1, groups=hidden, norm_cfg=norm_cfg, act_cfg=act_cfg),
            ConvModule(hidden, out_channels, 1, norm_cfg=norm_cfg, act_cfg=None))

    def forward(self, x):
        return x + self.conv(x) if self.residual else self.conv(x)


class PPM(nn.ModuleList):
    def __init__(self, pool_scales, in_channels, channels, conv_cfg, norm_cfg, act_cfg, align_corners):
        super().__init__(nn.Sequential(nn.AdaptiveAvgPool2d(s),
                                       ConvModule(in_channels, channels, 1, norm_cfg=norm_cfg, act_cfg=act_cfg))
                         for s in pool_scales)
        self.align_corners = align_corners

    def forward(self, x):
        return [resize(stage(x), size=x.shape[2:], mode="bilinear", align_corners=self.align_corners)
                for stage in self]


class Head(nn.Module):
    def __init__(self, convs, channels, num_classes):
        super().__init__()
        self.convs = nn.Sequential(*convs)
        self.dropout = nn.Dropout2d(0.1)
        self.conv_seg = nn.Conv2d(channels, num_classes, 1)

    def forward(self, x):
        return self.conv_seg(self.dropout(self.convs(x)))


def _load(repo):
    def module(**names):
        m = type(torch)("stub")
        m.__path__ = []
        m.__dict__.update(names)
        return m

    extra = {"mmcv.cnn": module(ConvModule=ConvModule, DepthwiseSeparableConvModule=DepthwiseSeparableConvModule),
             "mmseg.models.decode_heads": module(), "mmseg.models.decode_heads.psp_head": module(PPM=PPM),
             "mmseg.models.utils": module(InvertedResidual=InvertedResidual, resize=resize)}
    return load_official(repo / "mmseg/models/backbones/fast_scnn.py", "mmseg.models.backbones.fast_scnn", extra)


class FastSCNN(nn.Module):
    def __init__(self, num_classes=26):
        super().__init__()
        official = _load(get_repo("mmsegmentation", "https://github.com/open-mmlab/mmsegmentation", COMMIT))
        self.backbone = official.FastSCNN()
        self.decode_head = Head([DepthwiseSeparableConvModule(128, 128, 3, padding=1) for _ in range(2)],
                                128, num_classes)
        # two auxiliary heads, used only in training
        self.seghead_low = Head([ConvModule(128, 32, 3, padding=1, norm_cfg=BN)], 32, num_classes)
        self.seghead_high = Head([ConvModule(64, 32, 3, padding=1, norm_cfg=BN)], 32, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for head in (self.decode_head, self.seghead_low, self.seghead_high):
            nn.init.normal_(head.conv_seg.weight, 0, 0.01)

    def forward(self, x):
        high, low, fused = self.backbone(x)
        out = upsample(self.decode_head(fused), x)
        if not self.training:
            return out
        return out, upsample(self.seghead_low(low), x), upsample(self.seghead_high(high), x)


def build(num_classes, pretrained):
    return FastSCNN(num_classes)


def loss(out, y, criterion):
    main, low, high = out
    return criterion(main, y) + 0.4 * criterion(low, y) + 0.4 * criterion(high, y)


def is_head(name):
    return "decode_head" in name or "seghead_" in name
