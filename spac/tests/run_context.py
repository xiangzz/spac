"""Shared inputs and provenance for the numerical experiments."""
import platform
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]


def cifar_root(base=ROOT / "data"):
    """Match the primary loaders, allowing an existing legacy extraction."""
    current = base / "cifar10"
    if not (current / "cifar-10-batches-py").is_dir() and (base / "cifar-10-batches-py").is_dir():
        return base
    return current


def runtime(device):
    """Record numerical settings without host names or absolute paths."""
    cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    if cuda:
        index = torch.device(device).index
        cuda = index is None or index < torch.cuda.device_count()
    return {
        "python": platform.python_version(), "os": platform.system(),
        "torch": str(torch.__version__), "numpy": np.__version__,
        "threads": torch.get_num_threads(), "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if cuda else None,
        "cuda": torch.version.cuda if cuda else None,
        "cudnn": torch.backends.cudnn.version() if cuda else None,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32 if cuda else None,
        "matmul_tf32": torch.backends.cuda.matmul.allow_tf32 if cuda else None,
        "cudnn_deterministic": torch.backends.cudnn.deterministic if cuda else None,
        "cudnn_benchmark": torch.backends.cudnn.benchmark if cuda else None,
    }
