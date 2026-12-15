"""Create a compact frequency report for terms present in Chinese captions."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rsit.data import RemoteLexicon, load_records


def build_report(annotation_path: Path, lexicon_path: Path):
    records = load_records(annotation_path)
    lexicon = RemoteLexicon.from_json(lexicon_path)
    counts = Counter()
    images = {}
    for record in records:
        for item in lexicon.annotate(record.caption_zh):
            counts[item["canonical"]] += 1
            images.setdefault(item["canonical"], set()).add(record.image_id)
    terms = []
    for raw in lexicon.terms:
        canonical = raw["canonical"]
        terms.append(
            {
                "canonical": canonical,
                "aliases": raw["aliases"],
                "type": raw["type"],
                "english": raw.get("english", []),
                "caption_count": counts[canonical],
                "image_count": len(images.get(canonical, set())),
                "source": raw.get("source", "unknown"),
            }
        )
    return {"annotation_file": str(annotation_path), "records": len(records), "terms": terms}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--lexicon", default="data/vocab/remote_zh_lexicon.json")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = build_report(Path(args.annotations), Path(args.lexicon))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"records": report["records"], "terms": len(report["terms"])}, ensure_ascii=False))
