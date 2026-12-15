"""Train with audited inputs, validation selection and reproducible artifacts."""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
from src.rsit.checkpoint import load_checkpoint, restore_rng, save_checkpoint
from src.rsit.data import RemoteLexicon, load_records, validate_records
from src.rsit.dataset import RemoteCaptionDataset, collate_batch
from src.rsit.evaluation import evaluate_model
from src.rsit.experiment import read_config, provenance, write_json, seed_everything, seed_worker, optimizer_groups, check_checkpoint_config
from src.rsit.losses import multi_positive_contrastive_loss, semantic_consistency_loss
from src.rsit.model import build_model
from src.rsit.vision import build_image_transform


def train(args):
    import torch
    from torch.utils.data import DataLoader
    config = read_config(args.config, args.annotations, args.lexicon, args.image_root)
    if args.seed is not None:
        config["seed"] = args.seed
    opt = config["optimization"]
    if not config["model"].get("use_cqse", True) and float(opt.get("lambda_consistency", 0)) != 0:
        raise ValueError("Without CQSE, MVC is undefined; set lambda_consistency=0 explicitly")
    if int(opt["epochs"]) < 1 or int(opt["batch_size"]) < 2:
        raise ValueError("epochs >= 1 and batch_size >= 2 required")
    seed_everything(config.get("seed", 42), opt.get("deterministic", True))
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    data = config["data"]
    records = load_records(data["annotations"])
    audit = validate_records(records, data["image_root"], not args.allow_unreviewed, check_hashes=True)
    training = [r for r in records if r.split == "train"]
    validation = [r for r in records if r.split == "val"]
    if len({r.image_id for r in training}) < 2 or not validation:
        raise ValueError("Require at least two training images and a nonempty validation split")
    if opt.get("use_english_aux", False) and any(not r.caption_en.strip() for r in training):
        raise ValueError("English supervision requires nonempty English captions")
    lexicon = RemoteLexicon.from_json(data["lexicon"])
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if not args.resume and any(output.iterdir()):
        raise ValueError("Use an empty output directory to avoid overwriting an experiment")
    if args.resume and Path(args.resume).resolve().parent != output.resolve():
        raise ValueError("Resume in the original run directory to preserve best.pt and logs")
    generator = torch.Generator().manual_seed(config.get("seed", 42))
    dataset = RemoteCaptionDataset(training, data["image_root"], build_image_transform(train=True))
    loader = DataLoader(dataset, batch_size=int(opt["batch_size"]), shuffle=True,
                        num_workers=int(opt.get("num_workers", 0)), collate_fn=collate_batch,
                        worker_init_fn=seed_worker, generator=generator)
    model = build_model(config, lexicon, initialize_pretrained=not bool(args.resume)).to(device)
    optimizer = torch.optim.AdamW(optimizer_groups(model, opt), weight_decay=float(opt.get("weight_decay", 0.01)))
    metadata = provenance(config)
    metadata.update({"data_audit": audit, "allow_unreviewed": args.allow_unreviewed,
                     "text_model_revision": getattr(model.text_encoder.config, "_commit_hash", None),
                     "cuda_runtime": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                     "device": str(device), "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                     "parameters": sum(p.numel() for p in model.parameters())})
    start, best = 1, -1.0
    if args.resume:
        payload = load_checkpoint(args.resume, model, optimizer, device)
        check_checkpoint_config(payload, config, data["lexicon"])
        if payload["config"] != config or payload["metadata"]["sha256"] != metadata["sha256"]:
            raise ValueError("Resume requires unchanged config and input hashes")
        if payload["metadata"].get("source_sha256") != metadata["source_sha256"]:
            raise ValueError("Resume requires unchanged source code")
        if payload["metadata"].get("allow_unreviewed") != args.allow_unreviewed:
            raise ValueError("Resume must preserve the data review policy")
        start, best = payload["epoch"] + 1, payload["best_metric"]
        restore_rng(payload, generator)
    write_json(output / "config.json", config)
    write_json(output / "manifest.json", metadata)
    for epoch in range(start, int(opt["epochs"]) + 1):
        started = time.perf_counter()
        model.train()
        totals = {"loss": 0.0, "contrastive": 0.0, "consistency": 0.0, "english": 0.0}
        steps, skipped = 0, 0
        for batch in loader:
            keys = list(dict.fromkeys(batch["image_ids"]))
            if len(keys) < 2:
                skipped += 1
                continue
            positions = [batch["image_ids"].index(value) for value in keys]
            result = model(batch["images"][positions].to(device), batch["texts"])
            ids = {value: index for index, value in enumerate(keys)}
            text_ids = [ids[value] for value in batch["image_ids"]]
            contrastive = multi_positive_contrastive_loss(result["text"], result["image"], text_ids, list(range(len(keys))), model.temperature,
                hard_temperature=float(opt.get("hard_negative_temperature", 0.07)) if opt.get("use_dcl", True) else None)
            consistency = result["text"].new_zeros(())
            if float(opt.get("lambda_consistency", 0)):
                consistency = semantic_consistency_loss(result["text_raw"], result["text_enhanced"], result["text_structured"])
            english = result["text"].new_zeros(())
            if opt.get("use_english_aux", False):
                english = multi_positive_contrastive_loss(model.encode_english([r.caption_en for r in batch["records"]]), result["image"], text_ids, list(range(len(keys))), model.temperature)
            loss = float(opt.get("alpha_zh", 1.0)) * contrastive + float(opt.get("lambda_consistency", 0)) * consistency + float(opt.get("lambda_english_aux", 0)) * english
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                model.log_temperature.clamp_(min=-6.90775527898, max=0.0)
            for key, value in (("loss", loss), ("contrastive", contrastive), ("consistency", consistency), ("english", english)):
                totals[key] += float(value.detach())
            steps += 1
        if not steps:
            raise ValueError("No batches contained at least two distinct images")
        metrics = evaluate_model(model, validation, data["image_root"], int(opt["batch_size"]))
        improved = metrics["mR"] > best
        best = max(best, metrics["mR"])
        entry = {"epoch": epoch, **{key: value / steps for key, value in totals.items()},
                 "validation": metrics, "best_mR": best, "temperature": float(model.temperature.detach()),
                 "seconds": time.perf_counter() - started, "steps": steps, "skipped_batches": skipped,
                 "learning_rates": {g["name"]: g["lr"] for g in optimizer.param_groups}}
        with (output / "train.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
        print(json.dumps(entry, ensure_ascii=False))
        if improved:
            save_checkpoint(output / "best.pt", model, optimizer, epoch, config, metadata, best, generator)
        save_checkpoint(output / "last.pt", model, optimizer, epoch, config, metadata, best, generator)
        if args.stop_after_epoch is not None and epoch >= args.stop_after_epoch:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/rsicd_cn.json")
    parser.add_argument("--annotations")
    parser.add_argument("--lexicon")
    parser.add_argument("--image-root")
    parser.add_argument("--output-dir", default="runs/rsicd_cn/seed42")
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume", help="Resume an interrupted run from last.pt, with unchanged config")
    parser.add_argument("--stop-after-epoch", type=int, help="Stop cleanly after this epoch; resume keeps original total epochs")
    parser.add_argument("--allow-unreviewed", action="store_true", help="Development only; recorded in manifest")
    train(parser.parse_args())
