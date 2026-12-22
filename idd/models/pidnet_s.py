"""Official PIDNet-S (pinned commit). Plain cross-entropy instead of the official OHEM."""
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..labels import IGNORE
from .common import get_repo, gdrive_weights, load_matching, upsample

COMMIT = "4c158cf24ce432f0a8cb43364fae38d93cee0dc3"


class PIDNetS(nn.Module):
    """Training: returns (P-branch logits, main logits, boundary logits). Eval: main logits only."""
    def __init__(self, num_classes=26, pretrained=True):
        super().__init__()
        repo = get_repo("PIDNet", "https://github.com/XuJiacong/PIDNet", COMMIT)
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        from models.pidnet import PIDNet
        self.net = PIDNet(m=2, n=3, num_classes=num_classes, planes=32, ppm_planes=96, head_planes=128, augment=True)
        if pretrained:
            path = gdrive_weights("PIDNet_S_ImageNet*", "PIDNet_S_ImageNet.pth.tar",
                                  "1hIBp_8maRr60-B3PF0NVtaA6TYBvO4y-",
                                  "PIDNet-S ImageNet weights not found. Download PIDNet_S_ImageNet.pth.tar from the "
                                  "PIDNet GitHub README, upload it as a Kaggle dataset and attach it.")
            load_matching(self.net, path, "PIDNet-S")

    def forward(self, x):
        self.net.augment = self.training          # extra heads run only in training
        out = self.net(x)
        return tuple(upsample(t, x) for t in out) if self.training else upsample(out, x)


def boundary_target(y):
    # 1 where the label changes, widened by a few pixels (stands in for the official Canny + 4x4 dilation)
    t = y.unsqueeze(1).float()
    edge = (F.max_pool2d(t, 3, 1, 1) != -F.max_pool2d(-t, 3, 1, 1)).float()
    return F.max_pool2d(F.pad(edge, (1, 2, 1, 2)), 4, 1)[:, 0]


def loss(out, y):
    p, main, d = out
    d = d[:, 0].float()
    edge = boundary_target(y)
    pos = edge.mean()
    weight = torch.where(edge > 0, 1 - pos, pos)  # balance the few edge pixels against the rest
    loss_bd = 20.0 * F.binary_cross_entropy_with_logits(d, edge, weight=weight)
    y_edge = torch.where(torch.sigmoid(d.detach()) > 0.8, y, torch.full_like(y, IGNORE))
    loss_sb = F.cross_entropy(main, y_edge, ignore_index=IGNORE, reduction="sum") / (y_edge != IGNORE).sum().clamp(min=1)
    return (0.4 * F.cross_entropy(p, y, ignore_index=IGNORE)
            + F.cross_entropy(main, y, ignore_index=IGNORE) + loss_bd + loss_sb)


def build(num_classes, pretrained):
    return PIDNetS(num_classes, pretrained)


def is_head(name):
    return False
