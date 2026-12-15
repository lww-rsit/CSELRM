"""Multi-view text fusion with optional dimension-wise gating."""
from .local_relation import require_torch


def make_text_fusion(dim, hidden_dim=256, mode="vector", heads=8):
    torch, nn = require_torch()
    if mode not in {"vector", "scalar", "mean", "concat", "mha"}:
        raise ValueError(f"Unknown text fusion: {mode}")

    class TextFusion(nn.Module):
        def __init__(self):
            super().__init__()
            self.mode = mode
            if mode in {"vector", "scalar", "concat"}:
                out = 3 * dim if mode == "vector" else 3 if mode == "scalar" else dim
                self.network = nn.Sequential(nn.Linear(3 * dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, out))
            if mode in {"vector", "scalar"}:
                self.residual = nn.Linear(3 * dim, dim, bias=False)
                self.norm = nn.LayerNorm(dim)
            if mode == "mha":
                self.attention = nn.MultiheadAttention(dim, heads, batch_first=True)

        def forward(self, views, return_weights=False):
            stacked = torch.stack(views, dim=1)
            joined = torch.cat(views, dim=-1)
            weights = None
            if mode in {"vector", "scalar"}:
                weights = self.network(joined).reshape(-1, 3, dim if mode == "vector" else 1).softmax(1)
                fused = self.norm((weights * stacked).sum(1) + self.residual(joined))
            elif mode == "mean":
                fused = stacked.mean(1)
            elif mode == "concat":
                fused = self.network(joined)
            else:
                fused = self.attention(stacked, stacked, stacked, need_weights=False)[0].mean(1)
            return (fused, weights) if return_weights else fused

    return TextFusion()
