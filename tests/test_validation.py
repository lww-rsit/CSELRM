import dataclasses
import tempfile
import unittest
from pathlib import Path
from src.rsit.data import CaptionRecord, validate_records, RemoteLexicon
from src.rsit.metrics import retrieval_metrics


def record(**kwargs):
    return dataclasses.replace(CaptionRecord("a", "c1", "train", "a.jpg", "a", "图像"), **kwargs)


class DataAuditTests(unittest.TestCase):
    def test_split_leakage(self):
        with self.assertRaisesRegex(ValueError, "spans splits"):
            validate_records([record(), record(caption_id="c2", split="test")])

    def test_review_required(self):
        with self.assertRaisesRegex(ValueError, "Unreviewed"):
            validate_records([record()], require_reviewed=True)

    def test_file_hash_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "a.jpg").write_bytes(b"same image")
            Path(tmp, "b.jpg").write_bytes(b"same image")
            with self.assertRaisesRegex(ValueError, "Identical image"):
                validate_records([record(), record(image_id="b", caption_id="c2", image_path="b.jpg", split="test")], tmp, check_hashes=True)

    def test_subtypes_preserved(self):
        lexicon = RemoteLexicon.from_json(Path(__file__).resolve().parents[1] / "data/vocab/remote_zh_lexicon.json")
        self.assertEqual(lexicon.structure("河流湖泊海域")["object"], ["河流", "湖泊", "海域"])

    def test_multi_positive_metrics_and_ties(self):
        result = retrieval_metrics([[0.8, 0.9, 0.1], [0.1, 0.1, 0.9]], [[0, 1], [2]], (1, 2))
        self.assertEqual(result["R@1"], 100)
        self.assertEqual(retrieval_metrics([[1, 1]], [[1]], (1,))["R@1"], 0)

    def test_invalid_metrics(self):
        for scores, relevance in (([], []), ([[float("nan")]], [[0]]), ([[1]], [[]]), ([[1]], [[1]])):
            with self.assertRaises(ValueError):
                retrieval_metrics(scores, relevance)


try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "Requires torch")
class TensorTests(unittest.TestCase):
    def test_cosine_rank_ignores_norm(self):
        from src.rsit.evaluation import cosine_scores
        texts = torch.tensor([[1., 0.]])
        images = torch.tensor([[1., 0.], [100., 100.]])
        self.assertEqual(cosine_scores(texts, images).argmax().item(), 0)

    def test_multi_positive_loss_backward(self):
        from src.rsit.losses import multi_positive_contrastive_loss
        text = torch.randn(3, 4, requires_grad=True)
        image = torch.randn(2, 4, requires_grad=True)
        loss = multi_positive_contrastive_loss(text, image, [0, 0, 1], [0, 1], torch.tensor(.07))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(text.grad).all())
        with self.assertRaises(ValueError):
            multi_positive_contrastive_loss(text, image, [0, 0, 0], [0, 1], torch.tensor(.07))

    def test_grid_and_global_ablation(self):
        from src.rsit.local_relation import make_local_relation_module
        module = make_local_relation_module(8, 4, 3)
        seen = []
        module.region.register_forward_pre_hook(lambda mod, args: seen.append(args[0].shape[1]))
        features = torch.randn(2, 8, 7, 7, requires_grad=True)
        fused, _, _ = module(features)
        fused.square().sum().backward()
        self.assertEqual(seen, [9])
        module(features, use_local=False)
        self.assertEqual(seen, [9])

    def test_checkpoint_and_rng_roundtrip(self):
        from src.rsit.checkpoint import save_checkpoint, load_checkpoint, restore_rng
        model = torch.nn.Linear(4, 2)
        optimizer = torch.optim.AdamW(model.parameters())
        generator = torch.Generator().manual_seed(42)
        x = torch.randn(2, 4)
        expected = model(x).detach().clone()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "model.pt")
            save_checkpoint(path, model, optimizer, 1, {}, loader_generator=generator)
            expected_random = torch.rand(3)
            with torch.no_grad():
                model.weight.zero_()
            payload = load_checkpoint(path, model, optimizer)
            torch.testing.assert_close(model(x), expected)
            restore_rng(payload, generator)
            torch.testing.assert_close(torch.rand(3), expected_random)


if __name__ == "__main__":
    unittest.main()
