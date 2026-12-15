import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rsit.data import CaptionRecord, RemoteLexicon, load_records
from src.rsit.metrics import retrieval_metrics


class DataAndMetricsTests(unittest.TestCase):
    def test_loader_preserves_duplicate_captions_and_chinese_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "annotations.csv"
            with path.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=["image_id", "caption_id", "split", "image_path", "caption_en", "caption_zh"],
                )
                writer.writeheader()
                row = {
                    "image_id": "port_0",
                    "caption_id": "port_0__c01",
                    "split": "train",
                    "image_path": "images/port_0.jpg",
                    "caption_en": "many ships are in a port .",
                    "caption_zh": "港口中有许多船舶。",
                }
                writer.writerow(row)
                row["caption_id"] = "port_0__c02"
                writer.writerow(row)
            records = load_records(path)
            self.assertEqual(len(records), 2)
            self.assertEqual(records[0].caption_zh, "港口中有许多船舶。")
            self.assertEqual(records[0].caption_en, records[1].caption_en)
            self.assertNotEqual(records[0].caption_id, records[1].caption_id)

    def test_lexicon_extracts_terms_without_forcing_subtypes(self):
        lexicon = RemoteLexicon(
            {
                "terms": [
                    {"canonical": "船舶", "aliases": ["船只"], "type": "object"},
                    {"canonical": "靠近", "aliases": ["邻近"], "type": "relation"},
                    {"canonical": "许多", "aliases": ["大量"], "type": "quantity"},
                ]
            }
        )
        result = lexicon.annotate("靠近水体的港口区域，有许多船只。")
        self.assertEqual([item["canonical"] for item in result], ["靠近", "许多", "船舶"])
        self.assertNotIn("货船", {item["canonical"] for item in result})

    def test_lexicon_serializes_structured_semantics(self):
        lexicon = RemoteLexicon(
            {
                "terms": [
                    {"canonical": "港口", "aliases": [], "type": "scene"},
                    {"canonical": "船舶", "aliases": ["船只"], "type": "object"},
                ]
            }
        )
        structure = lexicon.structure("港口中有几艘船只。")
        self.assertEqual(structure["scene"], ["港口"])
        self.assertEqual(structure["object"], ["船舶"])

    def test_retrieval_metrics_use_image_to_caption_relevance(self):
        scores = [[0.9, 0.1], [0.2, 0.8]]
        relevance = [[0], [1]]
        result = retrieval_metrics(scores, relevance, ks=(1, 2))
        self.assertEqual(result["R@1"], 100.0)
        self.assertEqual(result["R@2"], 100.0)


if __name__ == "__main__":
    unittest.main()
