"""Small checkpoint helpers with explicit configuration metadata."""

from __future__ import annotations

from pathlib import Path


def save_checkpoint(path, model, optimizer, epoch, config, metadata=None, best_metric=None, loader_generator=None):
    try:
        import torch
    except ImportError as exc:
        raise ImportError("checkpointing requires torch") from exc
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    import random
    import numpy as np
    state = np.random.get_state()
    payload = {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "config": config,
               "metadata": metadata or {}, "best_metric": best_metric,
               "rng": {"python": random.getstate(), "numpy": [state[0], state[1].tolist(), *state[2:]],
                       "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(),
                       "loader": loader_generator.get_state() if loader_generator is not None else None}}
    temporary = Path(str(path) + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path, model, optimizer=None, map_location="cpu"):
    try:
        import torch
    except ImportError as exc:
        raise ImportError("checkpointing requires torch") from exc
    payload = torch.load(path, map_location=map_location, weights_only=True)
    model.load_state_dict(payload["model"])
    if optimizer is not None and payload.get("optimizer") is not None:
        optimizer.load_state_dict(payload["optimizer"])
    return payload


def restore_rng(payload, loader_generator):
    import random
    import numpy as np
    import torch
    rng = payload["rng"]
    random.setstate(rng["python"])
    state = rng["numpy"]
    np.random.set_state((state[0], np.asarray(state[1], dtype=np.uint32), *state[2:]))
    torch.set_rng_state(rng["torch"].cpu())
    if torch.cuda.is_available() and rng["cuda"]:
        torch.cuda.set_rng_state_all([value.cpu() for value in rng["cuda"]])
    if rng["loader"] is not None:
        loader_generator.set_state(rng["loader"].cpu())
