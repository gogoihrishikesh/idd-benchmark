"""STDC1-Seg from the official MichaelFan01/STDC-Seg (pinned commit).
Training returns 3 segmentation outputs and the 1/8 detail (boundary) output."""
import sys, types

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import get_repo, load_py, load_matching, gdrive_weights

COMMIT = "59ff37fbd693b99972c76fcefe97caa14aeb619f"
WEIGHTS = "STDCNet813M_73.91.tar"
FOLDER = "1wROFwRt8qWHD4jSo8Zu1gp1d6oYJ3ns1"


class _BN(nn.BatchNorm2d):
    """Stands in for the repo's InPlaceABNSync(activation='none'), which is plain batch norm and needs compiling."""
    def __init__(self, num_features, activation="none"):
        super().__init__(num_features)


def _official(repo):
    """Import the two model files without the repo's compiled 'modules' package."""
    stubs = {"nets": types.ModuleType("nets"), "modules": types.ModuleType("modules"),
             "modules.bn": types.ModuleType("modules.bn"),
             "nets.stdcnet": load_py(repo / "nets/stdcnet.py", "stdcnet_official")}
    stubs["modules.bn"].InPlaceABNSync = _BN
    before = {k: sys.modules.get(k) for k in stubs}
    sys.modules.update(stubs)
    try:
        return load_py(repo / "models/model_stages.py", "stdc_official")
    finally:
        for k, v in before.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


class STDC1Seg(nn.Module):
    def __init__(self, num_classes=26, pretrained=True):
        super().__init__()
        mod = _official(get_repo("STDC-Seg", "https://github.com/MichaelFan01/STDC-Seg", COMMIT))
        net = mod.BiSeNet("STDCNet813", num_classes, use_boundary_8=True)
        if pretrained:
            path = gdrive_weights("STDCNet813M*", WEIGHTS, "folder:" + FOLDER,
                                  "Download it from drive.google.com/drive/folders/" + FOLDER)
            load_matching(net.cp.backbone, path, "STDC1")
        for name in ("conv_last", "gap", "fc", "bn", "relu", "dropout", "linear"):   # classifier, never used here
            delattr(net.cp.backbone, name)                                           # (DDP rejects unused weights)
        self.cp, self.ffm, self.conv_out = net.cp, net.ffm, net.conv_out
        self.seghead_16, self.seghead_32, self.seghead_detail = net.conv_out16, net.conv_out32, net.conv_out_sp8

    def forward(self, x):
        _, _, feat8, _, cp8, cp16 = self.cp(x)
        up = lambda t: F.interpolate(t, x.shape[-2:], mode="bilinear", align_corners=True)
        out = up(self.conv_out(self.ffm(feat8, cp8)))
        if not self.training:
            return out
        return out, up(self.seghead_16(cp8)), up(self.seghead_32(cp16)), self.seghead_detail(feat8)


def detail_loss(logits, y):
    """Official DetailAggregateLoss: Laplacian edges of the label map at strides 1, 2 and 4, then BCE + Dice.
    (The official code also computes stride 8 but does not use it.)"""
    with torch.autocast(y.device.type, enabled=False):
        kernel = torch.tensor([-1., -1, -1, -1, 8, -1, -1, -1, -1], device=y.device).reshape(1, 1, 3, 3)
        lbl = y.unsqueeze(1).float()
        levels = [(F.conv2d(lbl, kernel, stride=s, padding=1).clamp(min=0)) for s in (1, 2, 4)]
        levels = [(F.interpolate(t, y.shape[-2:], mode="nearest") > 0.1).float() for t in levels]
        target = (0.6 * levels[0] + 0.3 * levels[1] + 0.1 * levels[2] > 0.1).float()
        logits = F.interpolate(logits.float(), y.shape[-2:], mode="bilinear", align_corners=True)
        bce = F.binary_cross_entropy_with_logits(logits, target)
        p, t = torch.sigmoid(logits).flatten(1), target.flatten(1)
        dice = (1 - (2 * (p * t).sum(1) + 1) / (p.sum(1) + t.sum(1) + 1)).mean()
    return bce + dice


def loss(out, y, criterion):
    main, aux16, aux32, detail = out
    return criterion(main, y) + criterion(aux16, y) + criterion(aux32, y) + detail_loss(detail, y)


def build(num_classes, pretrained):
    return STDC1Seg(num_classes, pretrained)


def is_head(name):
    return name.startswith(("ffm.", "conv_out.", "seghead_"))
