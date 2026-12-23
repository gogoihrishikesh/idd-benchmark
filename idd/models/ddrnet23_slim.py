"""Official ydhongHIT/DDRNet-23-slim (pinned commit). Main + 0.4 x auxiliary."""
import torch.nn as nn

from .common import get_repo, load_py, gdrive_weights, load_matching, upsample

COMMIT = "de0db317c5af4b0946231f475cf74ca4f51b8ac2"


class DDRNet23Slim(nn.Module):
    """Training: (main, auxiliary) logits. Eval: main logits only."""
    def __init__(self, num_classes=26, pretrained=True):
        super().__init__()
        repo = get_repo("DDRNet", "https://github.com/ydhongHIT/DDRNet", COMMIT)
        mod = load_py(repo / "segmentation/DDRNet_23_slim.py", "ddrnet_slim")
        self.net = mod.DualResNet(mod.BasicBlock, [2, 2, 2, 2], num_classes=num_classes, planes=32,
                                  spp_planes=128, head_planes=64, augment=True)
        if pretrained:
            path = gdrive_weights("DDRNet23s_imagenet*", "DDRNet23s_imagenet.pth",
                                  "1mg5tMX7TJ9ZVcAiGSB4PEihPtrJyalB4",
                                  "Download it from the link in the README of github.com/ydhongHIT/DDRNet")
            load_matching(self.net, path, "DDRNet-23-slim")

    def forward(self, x):
        self.net.augment = self.training
        out = self.net(x)
        return tuple(upsample(t, x) for t in out) if self.training else upsample(out, x)


def loss(out, y, criterion):
    return criterion(out[0], y) + 0.4 * criterion(out[1], y)


def build(num_classes, pretrained):
    return DDRNet23Slim(num_classes, pretrained)


def is_head(name):
    return False
