"""SeaFormer-Small + Light Head from the official fudan-zvg/SeaFormer (pinned commit).
The backbone file is the repo's own; the head is its LightHead written without mmsegmentation."""
import torch.nn as nn
import torch.nn.functional as F

from ._mm import ConvModule, load_official
from .common import get_repo, load_matching, gdrive_weights, upsample, standard_loss as loss

COMMIT = "435e27fc259759cb46c9e324ae85368eff364ec5"
WEIGHTS_ID = "1_jpChZPVDFbHfxZPQFL3wKPuDcDgEtPK"
BN = dict(type="BN")
# seaformer-seg/local_configs/seaformer/seaformer_small.py
CFGS = [[[3, 1, 16, 1], [3, 4, 24, 2], [3, 3, 24, 1]], [[5, 3, 48, 2], [5, 3, 48, 1]],
        [[3, 3, 96, 2], [3, 3, 96, 1]], [[5, 4, 160, 2]], [[3, 6, 192, 2]]]


class Fusion(nn.Module):
    def __init__(self, low, high, dim):
        super().__init__()
        self.local_embedding = ConvModule(low, dim, 1, norm_cfg=BN, act_cfg=None)
        self.global_act = ConvModule(high, dim, 1, norm_cfg=BN, act_cfg=None)

    def forward(self, x_low, x_high):
        gate = F.relu6(self.global_act(x_high) + 3) / 6
        return self.local_embedding(x_low) * upsample(gate, x_low)


class LightHead(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.fuse1 = Fusion(48, 160, 96)
        self.fuse2 = Fusion(96, 192, 128)
        self.linear_fuse = ConvModule(128, 128, 1, groups=128, norm_cfg=BN)
        self.dropout = nn.Dropout2d(0.1)
        self.conv_seg = nn.Conv2d(128, num_classes, 1)
        nn.init.normal_(self.conv_seg.weight, std=0.01)
        nn.init.zeros_(self.conv_seg.bias)

    def forward(self, feats):
        x = self.fuse2(self.fuse1(feats[0], feats[1]), feats[2])
        return self.conv_seg(self.dropout(self.linear_fuse(x)))


class SeaFormerSeg(nn.Module):
    def __init__(self, num_classes=26, pretrained=True):
        super().__init__()
        repo = get_repo("SeaFormer", "https://github.com/fudan-zvg/SeaFormer", COMMIT)
        mod = load_official(repo / "seaformer-seg/mmseg/models/backbones/seaformer.py", "sfpkg.backbones.seaformer")
        self.backbone = mod.SeaFormer(cfgs=CFGS, channels=[16, 24, 48, 96, 160, 192], emb_dims=[160, 192],
                                      key_dims=[16, 24], depths=[3, 3], num_heads=6, drop_path_rate=0.1,
                                      norm_cfg=BN)
        self.head = LightHead(num_classes)
        self.backbone.pretrained = None
        self.backbone.init_weights()
        if pretrained:
            path = gdrive_weights("SeaFormer_S*", "SeaFormer_S.pth", WEIGHTS_ID,
                                  "Download SeaFormer-Small (ImageNet) from drive.google.com/file/d/" + WEIGHTS_ID
                                  + " and name it SeaFormer_S.pth")
            load_matching(self.backbone, path, "SeaFormer-S")

    def forward(self, x):
        return upsample(self.head(self.backbone(x)), x)


def build(num_classes, pretrained):
    return SeaFormerSeg(num_classes, pretrained)


def is_head(name):
    return name.startswith("head.")
