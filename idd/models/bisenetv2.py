"""Official CoinCheung/BiSeNet V2 (pinned commit). Plain CE on main + 4 auxiliary outputs."""
import torch.nn as nn
import torch.nn.functional as F

from .common import get_repo, load_py, cross_entropy

COMMIT = "c299a2fe944674d0a97abfe3bae72c74ae8c740b"


class BiSeNetV2(nn.Module):
    """Training: 5 logits (main + 4 aux). Eval: main logits only."""
    def __init__(self, num_classes=26, pretrained=True):
        super().__init__()
        repo = get_repo("BiSeNet", "https://github.com/CoinCheung/BiSeNet", COMMIT)
        # the repo loads its own ImageNet backbone_v2.pth from GitHub when the model is built
        mod = load_py(repo / "lib/models/bisenetv2.py", "bisenetv2_official")
        if not pretrained:
            mod.BiSeNetV2.load_pretrain = lambda self: None
        self.net = mod.BiSeNetV2(num_classes, aux_mode="train")

    def forward(self, x):
        self.net.aux_mode = "train" if self.training else "eval"
        if self.training:
            return tuple(self.net(x))
        H, W = x.shape[-2:]                       # sizes must divide by 32 (720 does not): pad, then crop
        ph, pw = (-H) % 32, (-W) % 32
        out = self.net(F.pad(x, (0, pw, 0, ph)) if (ph or pw) else x)[0]
        return out[..., :H, :W]


def loss(out, y):
    return sum(cross_entropy(o, y) for o in out)


def build(num_classes, pretrained):
    return BiSeNetV2(num_classes, pretrained)


def is_head(name):
    return name.startswith(("net.head.", "net.aux"))
