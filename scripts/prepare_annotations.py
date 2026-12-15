"""Prepare a Chinese annotation file from an existing source CSV.

The source English text is never overwritten. A translation CSV must provide
caption_zh for every selected source record; missing translations fail loudly.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rsit.data import CaptionRecord, write_records_csv, write_records_jsonl


def source_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_translations(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = csv.DictReader(handle)
        result = {}
        for row in rows:
            key = row.get("source_record_index") or row.get("caption_en_sha256")
            if not key:
                raise ValueError("translation file needs source_record_index or caption_en_sha256")
            result[str(key)] = row
    return result


def prepare(source_csv: Path, translations_csv: Path, output_dir: Path, image_root: Path, split: str):
    translations = read_translations(translations_csv)
    with source_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        source_rows = list(csv.DictReader(handle))
    records = []
    for index, row in enumerate(source_rows, 1):
        translated = translations.get(str(index)) or translations.get(source_key(row["title"]))
        if translated is None or not translated.get("caption_zh", "").strip():
            raise ValueError(f"missing Chinese translation for source record {index}")
        filename = Path(row["filename"]).name
        image_id = Path(filename).stem
        records.append(
            CaptionRecord(
                image_id=image_id,
                caption_id=f"{image_id}__c{index:05d}",
                split=split,
                image_path=filename,
                caption_en=row["title"],
                caption_zh=translated["caption_zh"].strip(),
                scene_hint=image_id.rsplit("_", 1)[0],
                source_file=source_csv.name,
                source_record_index=index,
                source_image_path=row["filename"],
                translation_status=translated.get("translation_status", "pending_human_review"),
                quality_flags=tuple(filter(None, translated.get("quality_flags", "").split(";"))),
                review_notes=translated.get("review_notes", ""),
            )
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    write_records_csv(records, output_dir / "annotations.csv")
    write_records_jsonl(records, output_dir / "annotations.jsonl")
    manifest = {
        "records": len(records),
        "images": len({record.image_id for record in records}),
        "source_csv": str(source_csv),
        "source_sha256": hashlib.sha256(source_csv.read_bytes()).hexdigest(),
        "image_root": str(image_root),
        "translation_statuses": sorted({record.translation_status for record in records}),
        "note": "This command creates annotations only; it does not copy or publish images.",
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-csv", required=True)
    parser.add_argument("--translations-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--split", default="train")
    args = parser.parse_args()
    prepare(Path(args.source_csv), Path(args.translations_csv), Path(args.output_dir), Path(args.image_root), args.split)
