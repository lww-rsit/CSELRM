import unittest
from types import SimpleNamespace
from unittest.mock import patch
from src.rsit.data import RemoteLexicon
try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "Requires torch")
class ModelContracts(unittest.TestCase):
    def build(self, **flags):
        from src.rsit.model import build_model
        encoder = torch.nn.Linear(4, 4)
        encoder.config = SimpleNamespace(hidden_size=4)
        text = SimpleNamespace(encoder=encoder, tokenizer=None, max_length=64)
        vision = SimpleNamespace(backbone=torch.nn.Sequential(torch.nn.Conv2d(3, 8, 1), torch.nn.BatchNorm2d(8)), out_channels=8)
        config = {"model": {"projection_dim": 4, "region_grid": 2, **flags},
                  "optimization": {"learn_temperature": False, "temperature": .07}}
        with patch("src.rsit.model.TransformerTextEncoder", return_value=text), patch("src.rsit.model.VisionFeatureExtractor", return_value=vision):
            model = build_model(config, RemoteLexicon({"terms": []}))
        return model

    def test_cqse_off_only_encodes_raw_once(self):
        model = self.build(use_cqse=False)
        with patch.object(model, "_encode_text_branch", return_value=torch.ones(2, 4)) as encode:
            model.encode_text(["a", "b"])
            self.assertEqual(encode.call_count, 1)

    def test_saf_off_retains_all_inputs(self):
        model = self.build(use_saf=False)
        raw, enhanced, structured = [torch.full((2, 4), value) for value in (1., 2., 3.)]
        with patch.object(model, "_encode_text_branch", side_effect=[raw, enhanced, structured]):
            actual = model.encode_text(["a", "b"])[0]
        expected = model.text_projection(sum(p(x) for p, x in zip(model.view_projections, [raw, enhanced, structured])) / 3)
        torch.testing.assert_close(actual, expected)

    def test_fixed_temperature_and_frozen_modes(self):
        model = self.build(freeze_text_backbone=True, freeze_vision_backbone=True)
        model.train()
        self.assertFalse(model.text_encoder.training)
        self.assertFalse(model.vision_backbone.training)
        self.assertFalse(model.log_temperature.requires_grad)

    def test_optimizer_group_rates(self):
        from src.rsit.experiment import optimizer_groups
        model = self.build()
        groups = optimizer_groups(model, {"learning_rate": 1e-4, "backbone_learning_rate": 1e-5})
        self.assertEqual({g["name"]: g["lr"] for g in groups}, {"text_backbone": 1e-5, "vision_backbone": 1e-5, "heads": 1e-4})
        parameters = [id(p) for g in groups for p in g["params"]]
        self.assertEqual(len(parameters), len(set(parameters)))
        self.assertEqual(set(parameters), {id(p) for p in model.parameters() if p.requires_grad})


if __name__ == "__main__":
    unittest.main()
