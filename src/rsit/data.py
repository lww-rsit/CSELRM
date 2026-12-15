"""Dependency-light data and Chinese semantic lexicon utilities."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping


@dataclass(frozen=True)
class CaptionRecord:
    image_id: str
    caption_id: str
    split: str
    image_path: str
    caption_en: str
    caption_zh: str
    scene_hint: str = ""
    source_file: str = ""
    source_record_index: int = 0
    source_image_path: str = ""
    translation_status: str = "pending_human_review"
    quality_flags: tuple[str, ...] = ()
    review_notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["quality_flags"] = list(self.quality_flags)
        return value


def _split_flags(value: Any) -> tuple[str, ...]:
    if value is None or value == "":
        return ()
    if isinstance(value, list):
        return tuple(str(item) for item in value)
    return tuple(item for item in str(value).split(";") if item)


def _record_from_mapping(row: Mapping[str, Any], index: int) -> CaptionRecord:
    required = ("image_id", "caption_id", "split", "image_path", "caption_en", "caption_zh")
    missing = [key for key in required if key not in row]
    if missing:
        raise ValueError(f"missing annotation fields: {', '.join(missing)}")
    return CaptionRecord(
        image_id=str(row["image_id"]),
        caption_id=str(row["caption_id"]),
        split=str(row["split"]),
        image_path=str(row["image_path"]),
        caption_en=str(row["caption_en"]),
        caption_zh=str(row["caption_zh"]),
        scene_hint=str(row.get("scene_hint", "")),
        source_file=str(row.get("source_file", "")),
        source_record_index=int(row.get("source_record_index", index) or index),
        source_image_path=str(row.get("source_image_path", "")),
        translation_status=str(row.get("translation_status", "pending_human_review")),
        quality_flags=_split_flags(row.get("quality_flags")),
        review_notes=str(row.get("review_notes", "")),
    )


def load_records(path: str | Path) -> list[CaptionRecord]:
    """Load CSV or JSONL annotations without deduplicating captions."""
    path = Path(path)
    if path.suffix.lower() == ".jsonl":
        rows = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    else:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = csv.DictReader(handle)
            return [_record_from_mapping(row, i) for i, row in enumerate(rows, 1)]
    return [_record_from_mapping(row, i) for i, row in enumerate(rows, 1)]


def write_records_csv(records: Iterable[CaptionRecord], path: str | Path) -> None:
    records = list(records)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(records[0].to_dict()) if records else list(CaptionRecord.__dataclass_fields__)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            row = record.to_dict()
            row["quality_flags"] = ";".join(record.quality_flags)
            writer.writerow(row)


def write_records_jsonl(records: Iterable[CaptionRecord], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")


class RemoteLexicon:
    """Match Chinese domain terms while keeping relation and subtype distinctions."""

    def __init__(self, payload: Mapping[str, Any]):
        self.terms: list[dict[str, Any]] = []
        for raw in payload.get("terms", []):
            canonical = str(raw["canonical"])
            aliases = [str(value) for value in raw.get("aliases", [])]
            forms = sorted(set([canonical, *aliases]), key=len, reverse=True)
            self.terms.append(
                {
                    "canonical": canonical,
                    "aliases": aliases,
                    "english": [str(value) for value in raw.get("english", [])],
                    "type": str(raw.get("type", "other")),
                    "source": str(raw.get("source", "unknown")),
                    "forms": forms,
                    "verified_aliases": list(raw.get("verified_aliases", [])),
                }
            )

    @classmethod
    def from_json(cls, path: str | Path) -> "RemoteLexicon":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def annotate(self, text: str) -> list[dict[str, Any]]:
        matches: list[dict[str, Any]] = []
        for term in self.terms:
            for form in term["forms"]:
                for match in re.finditer(re.escape(form), text):
                    matches.append(
                        {
                            "surface": form,
                            "canonical": term["canonical"],
                            "type": term["type"],
                            "start": match.start(),
                            "end": match.end(),
                        }
                    )
        matches.sort(key=lambda item: (-(item["end"] - item["start"]), item["start"], item["canonical"]))
        selected: list[dict[str, Any]] = []
        occupied: list[tuple[int, int]] = []
        for item in matches:
            if any(item["start"] < end and start < item["end"] for start, end in occupied):
                continue
            selected.append(item)
            occupied.append((item["start"], item["end"]))
        return sorted(selected, key=lambda item: item["start"])

    def structure(self, text: str) -> dict[str, list[str]]:
        values = {"scene": [], "object": [], "attribute": [], "quantity": [], "relation": [], "other": []}
        for item in self.annotate(text):
            values.setdefault(item["type"], []).append(item["canonical"])
        return values

    def enhance(self, text: str) -> str:
        from .semantics import serialize_structure
        return text + " [结构:" + serialize_structure(self.parse(text)) + "]"

    def parse(self, text):
        from .semantics import parse_query
        return parse_query(text, self)

    def normalize_terms(self, text):
        from .semantics import normalize_with_spans
        normalized, _ = normalize_with_spans(text)
        verified = {term["canonical"]: term["verified_aliases"] for term in self.terms}
        for item in reversed(self.annotate(normalized)):
            if item["surface"] in verified[item["canonical"]]:
                normalized = normalized[:item["start"]] + item["canonical"] + normalized[item["end"]:]
        return normalized


def validate_records(records: Iterable[CaptionRecord], image_root=None, require_reviewed=False, check_hashes=False) -> dict[str, Any]:
    records = list(records)
    if not records:
        raise ValueError("No annotation records")
    image_ids = {record.image_id for record in records}
    caption_ids = [record.caption_id for record in records]
    per_image: dict[str, int] = {}
    identities, paths, hashes = {}, {}, {}
    for record in records:
        if not record.image_id.strip() or not record.caption_id.strip() or not record.image_path.strip():
            raise ValueError("Image ID, caption ID and path must be nonempty")
        if record.split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split {record.split!r}; expected train, val or test")
        identity = (record.split, record.image_path)
        if record.image_id in identities and identities[record.image_id] != identity:
            raise ValueError(f"Image ID spans splits or paths: {record.image_id}")
        identities[record.image_id] = identity
        if require_reviewed and (record.translation_status != "human_reviewed" or record.quality_flags):
            raise ValueError(f"Unreviewed or flagged caption: {record.caption_id}")
        if image_root is not None:
            path = (Path(image_root) / record.image_path).resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
            if path in paths and paths[path] != record.image_id:
                raise ValueError(f"Image file assigned multiple IDs: {path}")
            if path not in paths and check_hashes:
                from .experiment import sha256
                digest = sha256(path)
                if digest in hashes and hashes[digest] != record.split:
                    raise ValueError(f"Identical image bytes across splits: {path}")
                hashes[digest] = record.split
            paths[path] = record.image_id
        per_image[record.image_id] = per_image.get(record.image_id, 0) + 1
        if not record.caption_zh.strip():
            raise ValueError(f"empty Chinese caption: {record.caption_id}")
    if len(caption_ids) != len(set(caption_ids)):
        raise ValueError("caption_id values must be unique")
    return {
        "records": len(records),
        "images": len(image_ids),
        "caption_counts": sorted(set(per_image.values())),
        "splits": sorted({record.split for record in records}),
        "pending_human_review": sum(record.translation_status == "pending_human_review" for record in records),
        "image_hash_check": bool(check_hashes),
    }
