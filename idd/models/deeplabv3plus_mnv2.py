"""Standard DeepLabV3+ with MobileNetV2, output stride 16 (not the modified Baheti et al. 2020 version)."""
import torch
import torch.nn as nn
import torchvision

from .common import cbr, sep, upsample, standard_loss as loss


class DeepLabV3Plus(nn.Module):
    def __init__(self, num_classes=26, pretrained=True, rates=(6, 12, 18)):
        super().__init__()
        w = torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None
        f = torchvision.models.mobilenet_v2(weights=w, progress=False).features
        for idx in range(14, 18):                       # stride 32 -> 16, then dilate
            for c in f[idx].modules():
                if isinstance(c, nn.Conv2d) and c.kernel_size == (3, 3):
                    c.stride = (1, 1)
                    if idx > 14:
                        c.dilation, c.padding = (2, 2), (2, 2)
        self.low, self.high = f[:4], f[4:18]            # 24 ch @ 1/4, 320 ch @ 1/16
        self.aspp = nn.ModuleList([cbr(320, 256)] + [sep(320, 256, d=r) for r in rates])
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(320, 256, 1), nn.ReLU(inplace=True))
        self.project = nn.Sequential(cbr(256 * 5, 256), nn.Dropout(0.1))
        self.low_proj = cbr(24, 48)
        self.decoder = nn.Sequential(sep(256 + 48, 256), sep(256, 256), nn.Conv2d(256, num_classes, 1))

    def forward(self, x):
        low = self.low(x)
        high = self.high(low)
        feats = [b(high) for b in self.aspp]
        feats.append(self.pool(high).expand(-1, -1, *high.shape[-2:]))
        y = self.project(torch.cat(feats, 1))
        y = upsample(y, low)
        y = self.decoder(torch.cat([y, self.low_proj(low)], 1))
        return upsample(y, x)


def build(num_classes, pretrained):
    return DeepLabV3Plus(num_classes, pretrained)


def is_head(name):
    return False
