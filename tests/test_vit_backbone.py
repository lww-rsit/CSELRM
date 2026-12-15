import unittest
try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "Requires torch and torchvision")
class ViTBackboneTests(unittest.TestCase):
    def test_patch_features_match_encoder_and_backward(self):
        from src.rsit.vision import VisionFeatureExtractor
        from src.rsit.local_relation import make_local_relation_module
        extractor = VisionFeatureExtractor("vit_b_16", pretrained=False)
        backbone = extractor.backbone.eval()
        self.assertEqual(extractor.out_channels, 768)
        self.assertFalse(any("heads" in name for name, _ in backbone.named_parameters()))
        image = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            patches = backbone.conv_proj(image).flatten(2).transpose(1, 2)
            encoded = backbone.encoder(torch.cat([backbone.class_token.expand(1, -1, -1), patches], dim=1))
        features = backbone(image)
        self.assertEqual(features.shape, (1, 768, 14, 14))
        torch.testing.assert_close(features.flatten(2).transpose(1, 2), encoded[:, 1:])
        fusion = make_local_relation_module(768, 16, region_grid=7)
        seen = []
        fusion.region.register_forward_pre_hook(lambda module, args: seen.append(args[0].shape[1]))
        fused, _, _ = fusion(features)
        fused[:, 0].sum().backward()
        self.assertEqual(seen, [49])
        gradient = backbone.conv_proj.weight.grad
        self.assertIsNotNone(gradient)
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(gradient.abs().sum().item(), 0)
        with self.assertRaises(ValueError):
            backbone(torch.zeros(1, 3, 256, 256))

    def test_freeze_and_weight_selection(self):
        from unittest.mock import patch
        from torchvision.models import ViT_B_16_Weights
        from torchvision.models.vision_transformer import VisionTransformer
        from src.rsit.vision import VisionFeatureExtractor
        # Small fixture checks weight routing without downloading pretrained weights.
        tiny = VisionTransformer(image_size=224, patch_size=16, num_layers=1,
                                 num_heads=2, hidden_dim=8, mlp_dim=16)
        with patch("torchvision.models.vit_b_16", return_value=tiny) as factory:
            extractor = VisionFeatureExtractor("vit_b_16", pretrained=True, freeze=True)
        factory.assert_called_once_with(weights=ViT_B_16_Weights.IMAGENET1K_V1)
        self.assertTrue(all(not p.requires_grad for p in extractor.backbone.parameters()))


if __name__ == "__main__":
    unittest.main()
