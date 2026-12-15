"""Evaluate a saved model using the same cosine protocol as validation."""
import argparse
import json
from src.rsit.checkpoint import load_checkpoint
from src.rsit.data import RemoteLexicon, load_records, validate_records
from src.rsit.evaluation import evaluate_model
from src.rsit.experiment import read_config, check_checkpoint_config, provenance, sha256, write_json
from src.rsit.model import build_model


def evaluate(args):
    import torch
    config = read_config(args.config, args.annotations, args.lexicon, args.image_root)
    data = config["data"]
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    records = load_records(data["annotations"])
    audit = validate_records(records, data["image_root"], not args.allow_unreviewed, check_hashes=True)
    model = build_model(config, RemoteLexicon.from_json(data["lexicon"]), initialize_pretrained=False).to(device)
    payload = load_checkpoint(args.checkpoint, model, map_location=device)
    check_checkpoint_config(payload, config, data["lexicon"])
    metrics = evaluate_model(model, [r for r in records if r.split == args.split], data["image_root"], args.batch_size)
    result = {"split": args.split, **metrics, "seed": config.get("seed"), "epoch": payload["epoch"],
              "checkpoint_sha256": sha256(args.checkpoint), "config": config,
              "provenance": provenance(config), "data_audit": audit, "allow_unreviewed": args.allow_unreviewed,
              "training_allow_unreviewed": payload.get("metadata", {}).get("allow_unreviewed", True)}
    write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Saved run config.json")
    parser.add_argument("--annotations")
    parser.add_argument("--lexicon")
    parser.add_argument("--image-root")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device")
    parser.add_argument("--output", default="results/evaluation.json")
    parser.add_argument("--allow-unreviewed", action="store_true")
    evaluate(parser.parse_args())
