"""Deterministic seeding and runtime environment logging utilities."""

from __future__ import annotations

import os
import platform
import random
import sys
from typing import Any, Dict

import numpy as np


def seed_everything(seed: int = 42, deterministic_torch: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch/CUDA RNGs deterministically."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception:
                pass
    except ImportError:
        pass


def make_worker_init_fn(base_seed: int):
    """Return a DataLoader worker_init_fn for deterministic multi-worker loading."""

    def _init_fn(worker_id: int) -> None:
        worker_seed = base_seed + worker_id
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        try:
            import torch

            torch.manual_seed(worker_seed)
        except ImportError:
            pass

    return _init_fn


def get_hardware_provenance() -> Dict[str, Any]:
    """Capture exact GPU/CPU device provenance for training and audit metadata."""
    try:
        import torch

        if torch.cuda.is_available():
            return {
                "cuda_available": True,
                "cuda_version": str(torch.version.cuda),
                "device_name": str(torch.cuda.get_device_name(0)),
                "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 3),
            }
    except ImportError:
        pass
    return {"cuda_available": False, "device_name": "CPU"}


def collect_environment_info(seed: int) -> Dict[str, Any]:
    """Capture exact software and hardware versions for reproducibility manifests."""
    versions: Dict[str, str] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    for pkg in [
        "numpy",
        "scipy",
        "pandas",
        "pyarrow",
        "pydicom",
        "nibabel",
        "sklearn",
        "matplotlib",
        "seaborn",
        "torch",
        "yaml",
        "huggingface_hub",
    ]:
        try:
            mod = __import__(pkg)
            versions[pkg] = getattr(mod, "__version__", "unknown")
        except ImportError:
            versions[pkg] = "not_installed"

    return {
        "seed": seed,
        "versions": versions,
        "hardware": get_hardware_provenance(),
    }
