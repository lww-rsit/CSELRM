"""Grid self-attention and global-local visual gating."""
from __future__ import annotations


def require_torch():
    import torch
    import torch.nn as nn
    return torch, nn


def make_local_relation_module(in_channels, output_dim=None, region_grid=7,
                               attention_dim=256, mode="full"):
    """Fuse in dv dimensions; output_dim is an optional output projection."""
    torch, nn = require_torch()
    if region_grid < 1 or attention_dim < 1:
        raise ValueError("region_grid and attention_dim must be positive")
    if mode not in {"full", "global", "regions", "attention", "concat"}:
        raise ValueError(f"Unknown visual fusion: {mode}")

    class LocalRelationFusion(nn.Module):
        def __init__(self):
            super().__init__()
            self.pool = nn.AdaptiveAvgPool2d((region_grid, region_grid))
            self.region = nn.Identity()
            self.query = nn.Linear(in_channels, attention_dim, bias=False)
            self.key = nn.Linear(in_channels, attention_dim, bias=False)
            self.value = nn.Linear(in_channels, in_channels, bias=False)
            self.gate = nn.Sequential(nn.Linear(2 * in_channels, in_channels), nn.Sigmoid())
            self.concat = nn.Linear(2 * in_channels, in_channels) if mode == "concat" else None
            self.output = (nn.Identity() if output_dim in (None, in_channels)
                           else nn.Linear(in_channels, output_dim))

        def forward(self, feature_map, use_local=True):
            global_feature = feature_map.mean(dim=(2, 3))
            if not use_local or mode == "global":
                return self.output(global_feature), None, global_feature
            regions = self.region(self.pool(feature_map).flatten(2).transpose(1, 2))
            if mode == "regions":
                local = regions.mean(1)
            else:
                affinity = self.query(regions) @ self.key(regions).transpose(-1, -2)
                relation = (affinity / attention_dim ** 0.5).softmax(-1) @ self.value(regions)
                local = relation.mean(1)
            if mode in {"regions", "attention"}:
                fused = (global_feature + local) / 2
            elif mode == "concat":
                fused = self.concat(torch.cat([global_feature, local], -1))
            else:
                gate = self.gate(torch.cat([global_feature, local], -1))
                fused = gate * global_feature + (1 - gate) * local
            return self.output(fused), local, global_feature

    return LocalRelationFusion()
