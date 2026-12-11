"""Policy process startup RNG seeding; this does not promise deterministic kernels."""
from __future__ import annotations

import os
import random
from numbers import Integral

def validate_seed(seed):
    if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 4294967295]")
    return int(seed)


def configured_seed(config=None):
    """Explicit configuration wins over the launcher environment, then default 0."""
    value = (config or {}).get("seed")
    if value is None:
        value = int(os.environ.get("LIVINPOLICYLAB_SEED", "0"))
    return validate_seed(value)


def seed_everywhere(seed):
    """Reset Python, NumPy and installed PyTorch CPU/all-CUDA default RNGs.

    Private Generators and subprocesses need explicit adapter hooks. Never change
    sampling temperature, deterministic-kernel flags, or the algorithm itself.
    """
    seed = validate_seed(seed)
    random.seed(seed)
    import numpy as np

    np.random.seed(seed)
    libraries = ["python", "numpy"]
    try:
        import torch
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
    else:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        libraries.append("torch_cpu_cuda")
    os.environ["LIVINPOLICYLAB_SEED"] = str(seed)
    return {"seed": seed, "libraries": libraries,
            "deterministic_kernels_required": False}
