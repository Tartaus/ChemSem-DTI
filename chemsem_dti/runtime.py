"""Reproducible runtime, checkpoint I/O and JSON records."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import hashlib
import inspect
import json
import platform
from pathlib import Path
import numpy as np
import torch
from .encoders import set_seed


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def seed_all(seed, strict=False):
    set_seed(seed, deterministic=True)
    if strict:
        torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def load_checkpoint(path, map_location="cpu"):
    kwargs = {"map_location": map_location}
    if "weights_only" in inspect.signature(torch.load).parameters:
        kwargs["weights_only"] = True
    return torch.load(path, **kwargs)


def runtime_details(device):
    import rdkit
    import sklearn
    device = torch.device(device)
    return {"python": platform.python_version(), "torch": str(torch.__version__),
            "numpy": np.__version__, "rdkit": rdkit.__version__, "sklearn": sklearn.__version__,
            "device": str(device), "threads": torch.get_num_threads(),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "tf32": torch.backends.cuda.matmul.allow_tf32}


def config_path(name):
    return Path(__file__).resolve().parents[1] / "configs" / (name + ".json")


def source_hashes():
    return {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}


def check_feature_configs(left, right):
    names = ("esm_model", "target_dim", "max_nodes", "max_edges", "max_fragments",
             "ecfp_bins", "max_protein_tokens", "env_source", "env_bins")
    if any(left[k] != right[k] for k in names):
        raise ValueError("expert feature configurations differ")
