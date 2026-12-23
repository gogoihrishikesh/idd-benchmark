"""GCNet-S from the official gyyang23/GCNet (pinned commit). Trained from scratch, as the authors do.
For inference the training branches are merged into single convolutions (deploy_copy)."""
import copy

import torch.nn as nn

from ._mm import ConvModule, load_official, stubs
from .common import get_repo, load_py, upsample

COMMIT = "8b4c0abf82cfe13a39ae10d8431a554fc5b3284b"
BN = dict(type="BN")


class GCNetSeg(nn.Module):
    def __init__(self, num_classes=26):
        super().__init__()
        repo = get_repo("GCNet", "https://github.com/gyyang23/GCNet", COMMIT) / "mmsegmentation/mmseg/models"
        ppm = load_official(repo / "utils/ppm.py", "gcnet_ppm")
        with stubs() as modules:
            modules["mmseg.models.utils"].DAPPM = ppm.DAPPM
            official = load_py(repo / "backbones/gcnet.py", "gcnet_official")
        self.backbone = official.GCNet(channels=32, ppm_channels=128,
                                            num_blocks_per_stage=[4, 4, [5, 4], [5, 4], [2, 2]])
        self.head = self._head(128)
        self.seg = nn.Conv2d(64, num_classes, 1)
        self.seghead_c4 = nn.Sequential(self._head(64), nn.Conv2d(64, num_classes, 1))
        for part in (self.head, self.seg, self.seghead_c4):         # same init as the official head
            for m in part.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    @staticmethod
    def _head(channels):
        return nn.Sequential(nn.BatchNorm2d(channels), nn.ReLU(inplace=True),
                             ConvModule(channels, 64, 3, padding=1, norm_cfg=BN))

    def forward(self, x):
        out = self.backbone(x)
        if not self.training:
            return upsample(self.seg(self.head(out)), x)
        c4, c6 = out
        return upsample(self.seg(self.head(c6)), x), upsample(self.seghead_c4(c4), x)

    def deploy_copy(self):
        """The network that is timed: every GCBlock re-parameterised into one 3x3 convolution."""
        net = copy.deepcopy(self).eval()
        for block in [m for m in net.backbone.modules() if type(m).__name__ == "GCBlock"]:
            block.switch_to_deploy()
        return net


def loss(out, y, criterion):
    main, aux = out
    return criterion(main, y) + 0.4 * criterion(aux, y)


def build(num_classes, pretrained):
    return GCNetSeg(num_classes)


def is_head(name):
    return False
