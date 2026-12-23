"""
resnet_unet.py -- U-Net with a ResNet18 encoder (segmentation_models_pytorch) for Paper 2
(docs/results/model_vs_selection_protocol.md). The two versions differ ONLY in the encoder's starting weights:

  resnet18unet_imagenet  torchvision ResNet18_Weights.IMAGENET1K_V1 (the same weights as the frozen SMILE features)
  resnet18unet_random    random start

Same decoder start for the same seed, same input (grey value repeated to 3 channels, ImageNet mean / SD) in both.
"""
from __future__ import annotations

import torch
import torch.nn as nn

ARCHS = ("resnet18unet_random", "resnet18unet_imagenet")
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class GrayResNet18Unet(nn.Module):
    """(B,1,H,W) in [0,1] -> logits (B,1,H,W); H and W must be multiples of 32."""

    def __init__(self, imagenet: bool):
        super().__init__()
        import segmentation_models_pytorch as smp
        self.net = smp.Unet(encoder_name="resnet18", encoder_weights=None, in_channels=3, classes=1)
        if imagenet:
            from torchvision.models import ResNet18_Weights
            sd = dict(ResNet18_Weights.IMAGENET1K_V1.get_state_dict(progress=False, check_hash=True))
            sd.pop("fc.weight", None); sd.pop("fc.bias", None)
            own = {k for k in self.net.encoder.state_dict() if not k.endswith("num_batches_tracked")}   # counters: not in this file
            if {k for k in sd if not k.endswith("num_batches_tracked")} != own:
                raise RuntimeError(f"encoder keys differ from torchvision: {sorted(set(sd) ^ own)[:4]}")
            nn.Module.load_state_dict(self.net.encoder, sd, strict=True)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, x):
        return self.net((x.expand(-1, 3, -1, -1) - self.mean) / self.std)


def build(arch: str) -> GrayResNet18Unet:
    if arch not in ARCHS:
        raise ValueError(arch)
    return GrayResNet18Unet(imagenet=arch.endswith("imagenet"))
