"""Chinese text inputs and optional Transformer-backed encoding."""

from __future__ import annotations

from typing import Any, Iterable

from .data import RemoteLexicon


def structured_text(text: str, lexicon: RemoteLexicon) -> str:
    from .semantics import serialize_structure
    return serialize_structure(lexicon.parse(text))


def build_semantic_inputs(texts: Iterable[str], lexicon: RemoteLexicon,
                          synonyms=True, parsing=True) -> dict[str, list[str]]:
    texts = list(texts)
    normalized = [lexicon.normalize_terms(t) if synonyms else t for t in texts]
    structures = [structured_text(t, lexicon) for t in texts] if parsing else texts
    return {
        "raw": texts,
        "enhanced": [raw + (" [规范:" + norm + "]" if norm != raw else "") +
                     (" [结构:" + struct + "]" if parsing else "")
                     for raw, norm, struct in zip(texts, normalized, structures)],
        "structured": structures,
    }


class TransformerTextEncoder:
    """Mean-pooled Hugging Face encoder; imports heavy dependencies lazily."""

    def __init__(self, model_name: str, max_length: int = 64, freeze: bool = False):
        try:
            import torch.nn as nn
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise ImportError("TransformerTextEncoder requires transformers and torch; install requirements.txt") from exc
        self.nn = nn
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name)
        self.max_length = max_length
        if freeze:
            for parameter in self.encoder.parameters():
                parameter.requires_grad = False

    def as_module(self):
        return self.encoder

    def tokenize(self, texts: list[str], device: Any) -> dict[str, Any]:
        return self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(device)

    def encode(self, texts: list[str], device: Any) -> Any:
        tokens = self.tokenize(texts, device)
        outputs = self.encoder(**tokens)
        mask = tokens["attention_mask"].unsqueeze(-1).to(outputs.last_hidden_state.dtype)
        pooled = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        return pooled
