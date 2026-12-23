"""TopFormer-Base: official hustvl/TopFormer backbone (pinned commit) and a copy of its SimpleHead.
ImageNet weights: the authors' topformer-B-224-75.3.pth (shared as a Google Drive folder)."""
import torch.nn as nn

from ._mm import ConvModule, load_official
from .common import gdrive_weights, get_repo, load_matching, upsample, standard_loss as loss

COMMIT = "cc0f4369698bd813a0d8eefcdcf2d28d91080e21"
DRIVE = "folder:1NLz3QCDbaXJ2DeGxLPUfupZZbojceDJM"
WEIGHTS = "topformer-B-224-75.3.pth"
BN = dict(type="BN")
# kernel, expansion, channels, stride  (official topformer_base config)
CFG = [[3, 1, 16, 1], [3, 4, 32, 2], [3, 3, 32, 1], [5, 3, 64, 2], [5, 3, 64, 1],
       [3, 3, 128, 2], [3, 3, 128, 1], [5, 6, 160, 2], [5, 6, 160, 1], [3, 6, 160, 1]]


class Head(nn.Module):
    """Official SimpleHead: add the three feature maps, fuse with 1x1 conv, classify."""
    def __init__(self, num_classes, channels=128):
        super().__init__()
        self.linear_fuse = ConvModule(channels, channels, 1, norm_cfg=BN)
        self.dropout = nn.Dropout2d(0.1)
        self.conv_seg = nn.Conv2d(channels, num_classes, 1)
        nn.init.normal_(self.conv_seg.weight, 0, 0.01)
        nn.init.zeros_(self.conv_seg.bias)

    def forward(self, features):
        total = features[0]
        for f in features[1:]:
            total = total + upsample(f, total)
        return self.conv_seg(self.dropout(self.linear_fuse(total)))


class TopFormerB(nn.Module):
    def __init__(self, num_classes=26, pretrained=True):
        super().__init__()
        repo = get_repo("TopFormer", "https://github.com/hustvl/TopFormer", COMMIT)
        official = load_official(repo / "mmseg/models/backbones/topformer.py", "sfpkg.backbones.topformer")
        self.backbone = official.Topformer(cfgs=CFG, channels=[32, 64, 128, 160], out_channels=[None, 128, 128, 128],
                                           embed_out_indice=[2, 4, 6, 9], decode_out_indices=[1, 2, 3], depths=4,
                                           num_heads=8, c2t_stride=2, drop_path_rate=0.1, norm_cfg=BN)
        self.decode_head = Head(num_classes)
        self.backbone.pretrained = None
        self.backbone.init_weights()
        if pretrained:
            path = gdrive_weights("topformer-B*", WEIGHTS, DRIVE,
                                  f"Download it from https://drive.google.com/drive/folders/{DRIVE[7:]}")
            load_matching(self.backbone, path, "TopFormer-B")

    def forward(self, x):
        return upsample(self.decode_head(self.backbone(x)), x)


def build(num_classes, pretrained):
    return TopFormerB(num_classes, pretrained)


def is_head(name):
    return "decode_head" in name
