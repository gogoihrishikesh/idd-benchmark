"""LR-ASPP with MobileNetV3-Large from torchvision (ImageNet V1 encoder, fresh head)."""
import torch.nn as nn

from .common import standard_loss as loss


class LRASPP(nn.Module):
    def __init__(self, num_classes=26, pretrained=True):
        super().__init__()
        from torchvision.models import MobileNet_V3_Large_Weights
        from torchvision.models.segmentation import lraspp_mobilenet_v3_large
        backbone = MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None
        self.net = lraspp_mobilenet_v3_large(weights=None, weights_backbone=backbone, num_classes=num_classes)

    def forward(self, x):
        return self.net(x)["out"]


def build(num_classes, pretrained):
    return LRASPP(num_classes, pretrained)


def is_head(name):
    return "classifier." in name
