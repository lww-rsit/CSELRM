"""Torch dataset adapters for image-caption records."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

from .data import CaptionRecord


class RemoteCaptionDataset:
    def __init__(self, records: list[CaptionRecord], image_root: str | Path, transform):
        try:
            import torch
            from PIL import Image
        except ImportError as exc:
            raise ImportError("RemoteCaptionDataset requires torch and Pillow") from exc
        self.torch = torch
        self.Image = Image
        self.records = records
        self.image_root = Path(image_root)
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        path = self.image_root / record.image_path
        if not path.is_file():
            raise FileNotFoundError(f"image not found for {record.image_id}: {path}")
        with self.Image.open(path).convert("RGB") as image:
            tensor = self.transform(image) if self.transform else image.copy()
        return {"image": tensor, "text": record.caption_zh, "image_id": record.image_id, "record": record}


def collate_batch(batch):
    try:
        import torch
    except ImportError as exc:
        raise ImportError("collate_batch requires torch") from exc
    return {
        "images": torch.stack([item["image"] for item in batch]),
        "texts": [item["text"] for item in batch],
        "image_ids": [item["image_id"] for item in batch],
        "records": [item["record"] for item in batch],
    }


def unique_image_records(records: list[CaptionRecord]) -> list[CaptionRecord]:
    unique = OrderedDict()
    for record in records:
        unique.setdefault(record.image_id, record)
    return list(unique.values())
