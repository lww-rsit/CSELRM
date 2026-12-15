"""Multi-positive bidirectional contrastive and semantic consistency losses."""

from __future__ import annotations


def require_torch():
    try:
        import torch
        import torch.nn.functional as F
    except ImportError as exc:
        raise ImportError("Losses require PyTorch; install requirements.txt") from exc
    return torch, F


def hard_negative_log_weights(scores, positive, hard_temperature):
    """Detached log weights; each row preserves negative mass."""
    import math
    torch, _ = require_torch()
    if math.isnan(float(hard_temperature)) or float(hard_temperature) <= 0:
        raise ValueError("hard_temperature must be positive")
    negative = ~positive
    count = negative.sum(-1, keepdim=True)
    values = (scores.detach() / hard_temperature).masked_fill(positive, -torch.inf)
    # Empty negative rows are excluded by the objective, but must not create NaNs.
    values = torch.where(count > 0, values, torch.zeros_like(values))
    log_weight = values.log_softmax(-1) + count.clamp_min(1).log()
    return torch.where(negative & (count > 0), log_weight, torch.zeros_like(values))


def multi_positive_contrastive_loss(text, image, text_image_ids, image_ids, temperature,
                                    hard_temperature=None):
    torch, F = require_torch()
    text = F.normalize(text, dim=-1)
    image = F.normalize(image, dim=-1)
    temperature = torch.as_tensor(temperature, device=text.device, dtype=text.dtype)
    if temperature.numel() != 1 or not torch.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    scores = text @ image.t()
    logits = scores / temperature
    ids_text = torch.as_tensor(text_image_ids, device=logits.device)
    ids_image = torch.as_tensor(image_ids, device=logits.device)
    positive = ids_text[:, None].eq(ids_image[None, :])
    if not positive.any(dim=1).all() or not positive.any(dim=0).all():
        raise ValueError("Every text and image must have at least one positive")
    def directional_loss(values, similarities, mask):
        valid = mask.any(-1) & (~mask).any(-1)
        if not valid.any():
            return values.sum() * 0.0
        values, similarities, mask = values[valid], similarities[valid], mask[valid]
        log_weights = (torch.zeros_like(values) if hard_temperature is None else
                       hard_negative_log_weights(similarities, mask, hard_temperature))
        denominator = (values + log_weights).logsumexp(-1)
        numerator = values.masked_fill(~mask, 0).sum(-1) / mask.sum(-1)
        return (denominator - numerator).mean()
    return 0.5 * (directional_loss(logits, scores, positive) +
                  directional_loss(logits.t(), scores.t(), positive.t()))


def semantic_consistency_loss(raw, enhanced, structured):
    _, F = require_torch()
    raw = F.normalize(raw, dim=-1)
    enhanced = F.normalize(enhanced, dim=-1)
    structured = F.normalize(structured, dim=-1)
    return sum((1.0 - (a * b).sum(dim=-1)).mean()
               for a, b in ((raw, enhanced), (raw, structured), (enhanced, structured))) / 3.0
