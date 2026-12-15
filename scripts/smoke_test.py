"""Offline integration check with random tiny BERT and four demo images.

Scores from this script are software checks, never research results.
"""
import argparse
import dataclasses
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(output):
    import torch
    from transformers import BertConfig, BertModel, BertTokenizer
    from src.rsit.data import load_records, write_records_csv
    from src.rsit.experiment import write_json
    torch.manual_seed(42)
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Smoke output must be empty")
    output.mkdir(parents=True, exist_ok=True)
    encoder = output / "tiny_bert"
    encoder.mkdir()
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *list("图像桥梁港口船舶住宅区河流水体许多绿色白色")]
    (encoder / "vocab.txt").write_text("\n".join(dict.fromkeys(vocab)) + "\n", encoding="utf-8")
    BertTokenizer(vocab_file=str(encoder / "vocab.txt")).save_pretrained(encoder)
    BertModel(BertConfig(vocab_size=len(set(vocab)), hidden_size=32, num_hidden_layers=1,
                         num_attention_heads=4, intermediate_size=64)).save_pretrained(encoder)
    records = load_records(ROOT / "examples/annotations_demo.csv")
    ids = list(dict.fromkeys(r.image_id for r in records))
    if len(ids) != 4:
        raise ValueError("Smoke fixture expects four demo images")
    splits = dict(zip(ids, ["train", "train", "val", "test"]))
    records = [dataclasses.replace(r, split=splits[r.image_id]) for r in records]
    annotations = output / "annotations.csv"
    write_records_csv(records, annotations)
    config = json.loads((ROOT / "configs/rsicd_cn.json").read_text(encoding="utf-8"))
    config["model"].update(text_encoder=str(encoder), vision_pretrained=False, projection_dim=16, region_grid=3, text_dim=32, gate_hidden_dim=16, visual_attention_dim=16, english_encoder=str(encoder))
    config["optimization"].update(epochs=2, batch_size=32, num_workers=0)
    config["data"].update(image_root=str(ROOT / "examples"), annotations=str(annotations), lexicon=str(ROOT / "data/vocab/remote_zh_lexicon.json"))
    config_path = output / "smoke.json"
    write_json(config_path, config)
    run = output / "run"
    commands = [
        ["train.py", "--config", str(config_path), "--output-dir", str(run), "--device", "cpu", "--allow-unreviewed", "--stop-after-epoch", "1"],
        ["train.py", "--config", str(config_path), "--output-dir", str(run), "--resume", str(run / "last.pt"), "--device", "cpu", "--allow-unreviewed"],
        ["evaluate.py", "--config", str(run / "config.json"), "--checkpoint", str(run / "best.pt"), "--output", str(output / "evaluation.json"), "--device", "cpu", "--allow-unreviewed"],
        ["infer.py", "--config", str(run / "config.json"), "--checkpoint", str(run / "best.pt"), "--query", "河流上的桥梁", "--device", "cpu"],
    ]
    for command in commands:
        print("RUN", command[0], flush=True)
        result = subprocess.run([sys.executable, *command], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        (output / (command[0] + (".resume" if "--resume" in command else "") + ".log")).write_text(result.stdout + result.stderr, encoding="utf-8")
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)
    # Verify a resumed training trajectory against an uninterrupted run.
    uninterrupted = output / "uninterrupted"
    result = subprocess.run([sys.executable, "train.py", "--config", str(config_path), "--output-dir", str(uninterrupted),
                             "--device", "cpu", "--allow-unreviewed"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    (output / "uninterrupted.log").write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    resumed = torch.load(run / "last.pt", weights_only=True, map_location="cpu")
    reference = torch.load(uninterrupted / "last.pt", weights_only=True, map_location="cpu")
    for name in resumed["model"]:
        torch.testing.assert_close(resumed["model"][name], reference["model"][name], rtol=0, atol=0)
    write_json(output / "verification.json", {"passed": True, "resume_matches_uninterrupted_exactly": True, "purpose": "offline software integration only", "research_results": False, "commands": commands})
    print("Offline smoke test passed; metrics are NOT research results.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="runs/offline_smoke")
    main(parser.parse_args().output_dir)
