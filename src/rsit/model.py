"""Chinese image-text retrieval with CQSE, SAF and LFGF."""

from __future__ import annotations

from typing import Any

from .local_relation import make_local_relation_module, require_torch
from .text import TransformerTextEncoder, build_semantic_inputs
from .vision import VisionFeatureExtractor
from .fusion import make_text_fusion


def build_model(config: dict[str, Any], lexicon, initialize_pretrained=True):
    torch, nn = require_torch()
    model_cfg = config.get("model", {})

    class ChineseRSITRModel(nn.Module):
        def __init__(self):
            super().__init__()
            text_cfg = TransformerTextEncoder(
                model_cfg.get("text_encoder", "bert-base-chinese"),
                max_length=int(model_cfg.get("max_length", 64)),
                freeze=bool(model_cfg.get("freeze_text_backbone", False)),
            )
            vision_cfg = VisionFeatureExtractor(
                model_cfg.get("vision_encoder", "vit_b_16"),
                pretrained=initialize_pretrained and bool(model_cfg.get("vision_pretrained", True)),
                freeze=bool(model_cfg.get("freeze_vision_backbone", False)),
            )
            projection_dim = int(model_cfg.get("projection_dim", 256))
            self.use_cqse = bool(model_cfg.get("use_cqse", True))
            self.use_saf = bool(model_cfg.get("use_saf", True))
            self.use_lfgf = bool(model_cfg.get("use_lfgf", True))
            self.cqse_synonyms = bool(model_cfg.get("cqse_synonyms", True))
            self.cqse_parsing = bool(model_cfg.get("cqse_parsing", True))
            self.freeze_text = bool(model_cfg.get("freeze_text_backbone", False))
            self.freeze_vision = bool(model_cfg.get("freeze_vision_backbone", False))
            encoder_dim = int(text_cfg.encoder.config.hidden_size)
            text_dim = int(model_cfg.get("text_dim", encoder_dim))
            self.text_encoder = text_cfg.encoder
            self.tokenizer = text_cfg.tokenizer
            self.max_length = text_cfg.max_length
            self.vision_backbone = vision_cfg.backbone
            self.view_projections = nn.ModuleList([nn.Linear(encoder_dim, text_dim) for _ in range(3)])
            self.text_fusion = make_text_fusion(text_dim, int(model_cfg.get("gate_hidden_dim", 256)),
                model_cfg.get("text_fusion", "vector") if self.use_saf else "mean",
                int(model_cfg.get("text_attention_heads", 8)))
            self.text_projection = nn.Linear(text_dim, projection_dim)
            self.local_fusion = make_local_relation_module(vision_cfg.out_channels,
                region_grid=int(model_cfg.get("region_grid", 7)),
                attention_dim=int(model_cfg.get("visual_attention_dim", 256)),
                mode=model_cfg.get("visual_fusion", "full"))
            self.image_projection = nn.Linear(vision_cfg.out_channels, projection_dim)
            self.english_encoder = None
            if config.get("optimization", {}).get("use_english_aux", False):
                english = TransformerTextEncoder(model_cfg.get("english_encoder", "bert-base-uncased"),
                    max_length=self.max_length, freeze=bool(model_cfg.get("freeze_english_backbone", False)))
                self.english_encoder, self.english_tokenizer = english.encoder, english.tokenizer
                self.english_adapter = nn.Linear(int(english.encoder.config.hidden_size), text_dim)
            initial_temperature = float(config.get("optimization", {}).get("temperature", 0.07))
            if initial_temperature <= 0:
                raise ValueError("temperature must be positive")
            self.log_temperature = nn.Parameter(torch.tensor(initial_temperature).log(), requires_grad=bool(config.get("optimization", {}).get("learn_temperature", True)))

        def train(self, mode=True):
            super().train(mode)
            if self.freeze_text:
                self.text_encoder.eval()
            if self.freeze_vision:
                self.vision_backbone.eval()
            if self.english_encoder is not None and model_cfg.get("freeze_english_backbone", False):
                self.english_encoder.eval()
            return self

        @property
        def temperature(self):
            return self.log_temperature.exp().clamp(0.001, 1.0)

        def _encode_text_branch(self, texts, device):
            tokens = self.tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(device)
            outputs = self.text_encoder(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1).to(outputs.dtype)
            return (outputs * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)

        def encode_text(self, texts: list[str]):
            device = next(self.parameters()).device
            raw = self.view_projections[0](self._encode_text_branch(texts, device))
            if not self.use_cqse:
                return self.text_projection(raw), raw, raw, raw
            inputs = build_semantic_inputs(texts, lexicon, self.cqse_synonyms, self.cqse_parsing)
            enhanced = self.view_projections[1](self._encode_text_branch(inputs["enhanced"], device))
            structured = self.view_projections[2](self._encode_text_branch(inputs["structured"], device))
            fused = self.text_fusion([raw, enhanced, structured])
            return self.text_projection(fused), raw, enhanced, structured

        def encode_raw_text(self, texts):
            return self.text_projection(self.view_projections[0](self._encode_text_branch(texts, next(self.parameters()).device)))

        def encode_english(self, texts):
            if self.english_encoder is None:
                raise ValueError("English auxiliary branch is disabled")
            device = next(self.parameters()).device
            tokens = self.english_tokenizer(texts, padding=True, truncation=True,
                max_length=self.max_length, return_tensors="pt").to(device)
            output = self.english_encoder(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1).to(output.dtype)
            pooled = (output * mask).sum(1) / mask.sum(1).clamp_min(1)
            return self.text_projection(self.english_adapter(pooled))

        def encode_image(self, images):
            feature_map = self.vision_backbone(images)
            fused, local, global_feature = self.local_fusion(feature_map, use_local=self.use_lfgf)
            return self.image_projection(fused), local, global_feature

        def forward(self, images, texts):
            image, local, global_feature = self.encode_image(images)
            text, raw, enhanced, structured = self.encode_text(texts)
            return {
                "image": image,
                "text": text,
                "text_raw": raw,
                "text_enhanced": enhanced,
                "text_structured": structured,
                "local": local,
                "global": global_feature,
            }

    return ChineseRSITRModel()
