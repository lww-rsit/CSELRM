"""Configuration, provenance and reproducible experiment utilities."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import random
from pathlib import Path


def read_config(path, annotations=None, lexicon=None, image_root=None):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    # Paths are relative to the working directory, as shown in README.
    for key, override in (("annotations", annotations), ("lexicon", lexicon), ("image_root", image_root)):
        config["data"][key] = str(Path(override or config["data"][key]).resolve())
    return config


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def provenance(config):
    packages = {}
    for name in ("torch", "torchvision", "transformers", "numpy", "Pillow"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "not installed"
    root = Path(__file__).resolve().parents[2]
    sources = [*root.glob("*.py"), *root.joinpath("src").rglob("*.py"), *root.joinpath("scripts").glob("*.py")]
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": packages, "source_sha256": {p.relative_to(root).as_posix(): sha256(p) for p in sorted(sources)},
            "sha256": {key: sha256(config["data"][key]) for key in ("annotations", "lexicon")}}


def seed_everything(seed, deterministic=True):
    import os
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id):
    import numpy as np
    import torch
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def optimizer_groups(model, optimization):
    groups = {"text_backbone": [], "vision_backbone": [], "heads": []}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            group = "text_backbone" if name.startswith(("text_encoder.", "english_encoder.")) else "vision_backbone" if name.startswith("vision_backbone.") else "heads"
            groups[group].append(parameter)
    return [{"name": name, "params": params,
             "lr": float(optimization.get("learning_rate", 1e-4) if name == "heads" else optimization.get("backbone_learning_rate", 1e-5))}
            for name, params in groups.items() if params]


def check_checkpoint_config(payload, config, lexicon_path):
    if payload["config"]["model"] != config["model"]:
        raise ValueError("Model configuration differs from checkpoint; use the saved config.json")
    if payload["config"].get("seed") != config.get("seed") or payload["config"].get("optimization") != config.get("optimization"):
        raise ValueError("Seed or training protocol differs from checkpoint")
    expected = payload.get("metadata", {}).get("sha256", {}).get("lexicon")
    if expected and expected != sha256(lexicon_path):
        raise ValueError("Lexicon differs from the training artifact")
