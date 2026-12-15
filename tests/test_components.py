import math
import unittest
from pathlib import Path
import torch
from src.rsit.data import RemoteLexicon
from src.rsit.semantics import parse_query
from src.rsit.losses import hard_negative_log_weights, multi_positive_contrastive_loss, semantic_consistency_loss
from src.rsit.fusion import make_text_fusion


class ModelComponentTests(unittest.TestCase):
    def test_negative_mass_detached_and_direction_specific(self):
        scores = torch.tensor([[.9, .2, .6], [.7, .8, .1], [.4, .5, .9]], requires_grad=True)
        mask = torch.eye(3, dtype=torch.bool)
        weights = hard_negative_log_weights(scores, mask, .2).exp()
        self.assertFalse(weights.requires_grad)
        torch.testing.assert_close(weights.masked_fill(mask, 0).sum(1), torch.full((3,), 2.))
        torch.testing.assert_close(weights[mask], torch.ones(3))
        self.assertGreater(weights[0, 2], weights[0, 1])
        reverse = hard_negative_log_weights(scores.t(), mask.t(), .2).exp()
        self.assertFalse(torch.allclose(weights.t(), reverse))

    def test_dcl_matches_direct_formula_and_gradients(self):
        torch.manual_seed(10)
        text = torch.randn(4, 5, dtype=torch.double, requires_grad=True)
        image = torch.randn(3, 5, dtype=torch.double, requires_grad=True)
        temp = torch.tensor(.3, dtype=torch.double, requires_grad=True)
        ids = torch.tensor([0, 0, 1, 2])
        mask = ids[:, None] == torch.arange(3)[None, :]
        scores = torch.nn.functional.normalize(text, dim=-1) @ torch.nn.functional.normalize(image, dim=-1).t()
        losses = []
        for values, positives in ((scores, mask), (scores.t(), mask.t())):
            rows = []
            for row, pos in zip(values, positives):
                neg = ~pos
                weights = (row[neg].detach() / .2).softmax(0) * neg.sum()
                denom = (row[pos] / temp).exp().sum() + (weights * (row[neg] / temp).exp()).sum()
                rows.append(-(row[pos] / temp - denom.log()).mean())
            losses.append(torch.stack(rows).mean())
        reference = sum(losses) / 2
        actual = multi_positive_contrastive_loss(text, image, ids, [0,1,2], temp, .2)
        torch.testing.assert_close(actual, reference)
        expected_grads = torch.autograd.grad(reference, (text, image, temp), retain_graph=True)
        actual_grads = torch.autograd.grad(actual, (text, image, temp))
        for expected, grad in zip(expected_grads, actual_grads):
            torch.testing.assert_close(grad, expected)

    def test_uniform_limit_and_no_negatives(self):
        t, i = torch.randn(4, 6), torch.randn(3, 6)
        args = (t, i, [0,0,1,2], [0,1,2], .07)
        torch.testing.assert_close(multi_positive_contrastive_loss(*args, math.inf), multi_positive_contrastive_loss(*args))
        self.assertEqual(multi_positive_contrastive_loss(t[:2], i[:1], [0,0], [0], .001, .001).item(), 0.)
        for value in (0, -1, float('nan')):
            with self.assertRaises(ValueError):
                multi_positive_contrastive_loss(*args, value)

    def test_mvc_all_three_pairs(self):
        a, b, c = torch.tensor([[1.,0.]]), torch.tensor([[0.,1.]]), torch.tensor([[-1.,0.]])
        self.assertAlmostEqual(semantic_consistency_loss(a,b,c).item(), 4/3, places=6)

    def test_saf_weights_and_residual(self):
        fusion = make_text_fusion(4, 3)
        views = [torch.randn(2,4,requires_grad=True) for _ in range(3)]
        result, weights = fusion(views, return_weights=True)
        torch.testing.assert_close(weights.sum(1), torch.ones(2,4))
        reference = fusion.norm(sum(weights[:,k] * views[k] for k in range(3)) + fusion.residual(torch.cat(views,-1)))
        torch.testing.assert_close(result, reference)
        result[:,0].sum().backward()
        self.assertTrue(all(v.grad.abs().sum() > 0 for v in views))

    def test_visual_formula(self):
        from src.rsit.local_relation import make_local_relation_module
        module = make_local_relation_module(8, region_grid=2, attention_dim=3)
        x = torch.randn(2,8,4,4)
        fused, local, glob = module(x)
        regions = module.pool(x).flatten(2).transpose(1,2)
        reference_local = ((module.query(regions) @ module.key(regions).transpose(1,2) / math.sqrt(3)).softmax(-1) @ module.value(regions)).mean(1)
        torch.testing.assert_close(local, reference_local)
        gate = module.gate(torch.cat([glob,local],-1))
        torch.testing.assert_close(fused, gate * glob + (1-gate) * local)
        torch.testing.assert_close(module(x, use_local=False)[0], x.mean((2,3)))

    def test_english_branch_is_independent_and_trainable(self):
        import tempfile
        from types import SimpleNamespace
        from unittest.mock import patch
        from transformers import BertConfig, BertModel, BertTokenizer
        from src.rsit.model import build_model
        from src.rsit.experiment import optimizer_groups
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'vocab.txt').write_text('[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nship\nport\n',encoding='utf-8')
            BertTokenizer(vocab_file=str(root / 'vocab.txt')).save_pretrained(root)
            BertModel(BertConfig(vocab_size=7, hidden_size=8,num_hidden_layers=1,
                num_attention_heads=2,intermediate_size=16)).save_pretrained(root)
            cfg = {'model': {'text_encoder':directory, 'english_encoder':directory,
                'projection_dim':4, 'text_dim':8},'optimization': {'use_english_aux':True}}
            vision = SimpleNamespace(backbone=torch.nn.Conv2d(3,8,1),out_channels=8)
            with patch('src.rsit.model.VisionFeatureExtractor',return_value=vision):
                model = build_model(cfg,RemoteLexicon({'terms':[]}))
            self.assertIsNot(model.text_encoder,model.english_encoder)
            embedding = model.encode_english(['ship','port'])
            embedding.square().sum().backward()
            self.assertTrue(any(p.grad is not None for p in model.english_encoder.parameters()))
            self.assertTrue(all(p.grad is None for p in model.text_encoder.parameters()))
            groups = optimizer_groups(model,{})
            backbone_ids = {id(p) for g in groups if g['name']=='text_backbone' for p in g['params']}
            self.assertTrue(all(id(p) in backbone_ids for p in model.english_encoder.parameters()))
            with patch.object(model.english_encoder,'forward',side_effect=AssertionError('English used during Chinese retrieval')):
                self.assertEqual(model.encode_text(['船'])[0].shape,(1,4))


class SemanticTests(unittest.TestCase):
    def setUp(self):
        self.lexicon = RemoteLexicon.from_json(Path(__file__).resolve().parents[1] / 'data/vocab/remote_zh_lexicon.json')

    def test_example_and_negation(self):
        for text, negative in [('两艘船位于仓库左侧',False), ('两艘船不在仓库左侧',True)]:
            parsed = parse_query(text, self.lexicon)
            self.assertEqual(parsed['scene'], [])
            self.assertEqual(parsed['quantity'][0]['value'], 2)
            self.assertEqual(parsed['quantity'][0]['object_id'], 'o1')
            rel = parsed['relation'][0]
            self.assertEqual((rel['subject'],rel['object'],rel['predicate'],rel['negated']), ('o1','o2','左侧',negative))
            self.assertEqual(text[slice(*rel['span'])], rel['surface'])

    def test_repeated_objects_intervals_attributes(self):
        text = '三至五艘红色船靠近两艘船'
        parsed = parse_query(text, self.lexicon)
        self.assertEqual(len(parsed['object']),2)
        self.assertEqual(parsed['quantity'][0]['value'],[3,5])
        self.assertEqual(parsed['quantity'][1]['object_id'],'o2')
        self.assertEqual(parsed['attribute'][0]['object_id'],'o1')

    def test_unicode_unknown_and_fixed_fields(self):
        from src.rsit.text import build_semantic_inputs
        text = '２艘船与未知设施'
        parsed = self.lexicon.parse(text)
        self.assertEqual(parsed['quantity'][0]['value'],2)
        self.assertEqual(parsed['quantity'][0]['surface'],'２艘')
        self.assertTrue(any('未知设施' in p['surface'] for p in parsed['unparsed']))
        inputs = build_semantic_inputs([text],self.lexicon)
        self.assertEqual(inputs['raw'],[text])
        self.assertIn('关系:空',inputs['structured'][0])
        self.assertTrue(inputs['enhanced'][0].startswith(text))

    def test_ambiguous_components_remain_unparsed(self):
        for text in ['至少两艘船', '大约三艘船', '3.5艘船']:
            parsed = self.lexicon.parse(text)
            self.assertEqual(parsed['quantity'], [])
            self.assertTrue(parsed['unparsed'])
        self.assertEqual(self.lexicon.parse('船和仓库位于桥梁左侧')['relation'], [])

    def test_all_ablation_fusions_backward(self):
        from src.rsit.local_relation import make_local_relation_module
        for mode in ('mean','concat','mha','scalar','vector'):
            module = make_text_fusion(8, 4, mode, heads=2)
            views = [torch.randn(2,8,requires_grad=True) for _ in range(3)]
            result = module(views)
            result[:,0].sum().backward()
            self.assertTrue(all(v.grad is not None and torch.isfinite(v.grad).all() for v in views))
        for mode in ('global','regions','attention','concat','full'):
            module = make_local_relation_module(8, region_grid=2, attention_dim=4,mode=mode)
            x = torch.randn(2,8,4,4,requires_grad=True)
            module(x)[0].square().sum().backward()
            self.assertTrue(torch.isfinite(x.grad).all())


if __name__ == '__main__':
    unittest.main()
