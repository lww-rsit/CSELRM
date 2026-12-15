"""Run text-to-image retrieval for one Chinese query."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.rsit.checkpoint import load_checkpoint
from src.rsit.data import RemoteLexicon, load_records
from src.rsit.dataset import RemoteCaptionDataset, collate_batch, unique_image_records
from src.rsit.model import build_model
from src.rsit.vision import build_image_transform
from src.rsit.evaluation import cosine_scores
from src.rsit.experiment import read_config, check_checkpoint_config


def retrieve(args):
    try:
        import torch
        from torch.utils.data import DataLoader
    except ImportError as exc:
        raise SystemExit("Inference requires torch, torchvision and transformers. Install requirements.txt first.") from exc
    config = read_config(args.config, args.annotations, args.lexicon, args.image_root)
    data_cfg = config["data"]
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    records = [r for r in load_records(data_cfg["annotations"]) if r.split == args.split]
    if not records or args.topk < 1 or args.batch_size < 1:
        raise ValueError("Require nonempty split and positive topk/batch-size")
    image_records = unique_image_records(records)
    lexicon = RemoteLexicon.from_json(args.lexicon or data_cfg["lexicon"])
    model = build_model(config, lexicon, initialize_pretrained=False).to(device)
    payload = load_checkpoint(args.checkpoint, model, map_location=device)
    check_checkpoint_config(payload, config, data_cfg["lexicon"])
    model.eval()
    dataset = RemoteCaptionDataset(image_records, data_cfg["image_root"], build_image_transform(train=False))
    loader = DataLoader(dataset, batch_size=args.batch_size, collate_fn=collate_batch)
    with torch.no_grad():
        query = model.encode_text([args.query])[0]
        image_embeddings = []
        for batch in loader:
            image_embeddings.append(model.encode_image(batch["images"].to(device))[0])
        scores = cosine_scores(query, torch.cat(image_embeddings)).squeeze(0)
    topk = min(args.topk, len(image_records))
    indices = torch.argsort(scores, descending=True, stable=True)[:topk]
    values = scores[indices]
    result = [
        {"rank": rank + 1, "image_id": image_records[int(index)].image_id, "image_path": image_records[int(index)].image_path, "score": float(value)}
        for rank, (value, index) in enumerate(zip(values.cpu(), indices.cpu()))
    ]
    print(json.dumps({"query": args.query, "results": result}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True)
    parser.add_argument("--config", required=True, help="Saved run config.json")
    parser.add_argument("--image-root")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--annotations")
    parser.add_argument("--lexicon")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device")
    retrieve(parser.parse_args())
