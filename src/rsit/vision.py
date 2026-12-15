"""Global and local visual representation extraction."""

from __future__ import annotations

from typing import Any


def build_image_transform(size: int = 224, train: bool = True, horizontal_flip: bool = False):
    try:
        from torchvision import transforms
    except ImportError as exc:
        raise ImportError("Image transforms require torchvision; install requirements.txt") from exc
    return transforms.Compose(
        [
            transforms.Resize((size, size)),
            *([transforms.RandomHorizontalFlip()] if train and horizontal_flip else []),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


class ResNetFeatureExtractor:
    """Expose a ResNet feature map without committing to a detector checkpoint."""

    def __init__(self, name: str = "resnet18", pretrained: bool = True, freeze: bool = False):
        try:
            import torch.nn as nn
            from torchvision.models import get_model, get_model_weights
        except ImportError as exc:
            raise ImportError("ResNetFeatureExtractor requires torch and torchvision") from exc
        weights = None
        if pretrained:
            weights = get_model_weights(name).DEFAULT
        backbone = get_model(name, weights=weights)
        self.nn = nn
        self.backbone = nn.Sequential(*list(backbone.children())[:-2])
        self.out_channels = 512 if name in {"resnet18", "resnet34"} else 2048
        if freeze:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False

    def as_module(self):
        return self.backbone


class VisionFeatureExtractor:
    """Spatial features from ViT-B/16 patch tokens or ResNet."""

    def __init__(self, name="vit_b_16", pretrained=True, freeze=False):
        if name in {"resnet18", "resnet34", "resnet50", "resnet101", "resnet152"}:
            resnet = ResNetFeatureExtractor(name, pretrained, freeze)
            self.backbone, self.out_channels = resnet.backbone, resnet.out_channels
            return
        if name != "vit_b_16":
            raise ValueError(f"Unsupported visual encoder: {name}")
        import torch
        import torch.nn as nn
        from torchvision.models import vit_b_16, ViT_B_16_Weights

        vit = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None)

        class PatchBackbone(nn.Module):
            def __init__(self, model):
                super().__init__()
                self.conv_proj = model.conv_proj
                self.class_token = model.class_token
                self.encoder = model.encoder
                self.image_size = model.image_size
                self.patch_size = model.patch_size
                self.hidden_dim = model.hidden_dim

            def forward(self, images):
                if images.ndim != 4 or images.shape[1] != 3 or images.shape[-2:] != (self.image_size, self.image_size):
                    raise ValueError(f"ViT-B/16 expects [B, 3, {self.image_size}, {self.image_size}]")
                patches = self.conv_proj(images)
                batch, channels, height, width = patches.shape
                tokens = patches.flatten(2).transpose(1, 2)
                tokens = torch.cat([self.class_token.expand(batch, -1, -1), tokens], dim=1)
                # Encoder includes pretrained positional embeddings and final LayerNorm.
                tokens = self.encoder(tokens)
                # CLS participates in attention; only patch tokens form spatial features.
                return tokens[:, 1:].transpose(1, 2).reshape(batch, channels, height, width)

        self.backbone = PatchBackbone(vit)
        self.out_channels = vit.hidden_dim
        if freeze:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False
