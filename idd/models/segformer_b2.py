"""SegFormer-B2: heavier REFERENCE model (not part of the lightweight ranking). ImageNet MiT-B2 encoder."""
import torch.nn as nn

from .common import upsample, standard_loss as loss


class SegFormerB2(nn.Module):
    def __init__(self, num_classes=26, pretrained=True):
        super().__init__()
        from transformers import SegformerConfig, SegformerForSemanticSegmentation
        if pretrained:
            cfg = SegformerConfig.from_pretrained("nvidia/mit-b2", num_labels=num_classes)
            self.net = SegformerForSemanticSegmentation.from_pretrained("nvidia/mit-b2", config=cfg,
                                                                        ignore_mismatched_sizes=True)
        else:
            self.net = SegformerForSemanticSegmentation(SegformerConfig(
                depths=[3, 4, 6, 3], hidden_sizes=[64, 128, 320, 512], decoder_hidden_size=768,
                num_labels=num_classes))

    def forward(self, x):
        return upsample(self.net(pixel_values=x).logits, x)


def build(num_classes, pretrained):
    return SegFormerB2(num_classes, pretrained)


def is_head(name):
    return "decode_head" in name
