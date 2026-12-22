"""SegFormer-B0: ImageNet MiT-B0 encoder, fresh all-MLP decoder."""
import torch.nn as nn

from .common import upsample, cross_entropy as loss


class SegFormerB0(nn.Module):
    def __init__(self, num_classes=26, pretrained=True):
        super().__init__()
        from transformers import SegformerConfig, SegformerForSemanticSegmentation
        if pretrained:
            cfg = SegformerConfig.from_pretrained("nvidia/mit-b0", num_labels=num_classes)
            self.net = SegformerForSemanticSegmentation.from_pretrained("nvidia/mit-b0", config=cfg,
                                                                        ignore_mismatched_sizes=True)
        else:                                            # SegformerConfig defaults are the B0 sizes
            self.net = SegformerForSemanticSegmentation(SegformerConfig(num_labels=num_classes))

    def forward(self, x):
        return upsample(self.net(pixel_values=x).logits, x)


def build(num_classes, pretrained):
    return SegFormerB0(num_classes, pretrained)


def is_head(name):
    return "decode_head" in name
