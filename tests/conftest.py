"""Pytest configuration for cross-platform runs.

Upstream HorizonKV test suites exercise the MLX (Apple Silicon) backends.
On Windows / Linux CI those imports are unavailable, so those files are
skipped at collection time instead of erroring.  The portable suites
(xio, torch_gqa) always run.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

_HERE = Path(__file__).resolve().parent

_HAS_MLX = importlib.util.find_spec("mlx") is not None
_HAS_VLLM = importlib.util.find_spec("vllm") is not None
_HAS_TORCH = importlib.util.find_spec("torch") is not None
_HAS_TF = importlib.util.find_spec("tensorflow") is not None

# Files that hard-require MLX / palimpsest (Apple Silicon stack).
_MLX_TESTS = {
    "test_fold.py",
    "test_qbox.py",
    "test_serial_equivalence.py",
    "test_stageH.py",
    "test_exact_graft.py",
    "test_vllm_connector.py",
    "test_mlx_x0.py",
    "test_x0_prefill.py",
    "test_horizonkv_universal.py",
    "test_gptq.py",
}

_TORCH_TESTS = {"test_torch_mla.py"}


def pytest_ignore_collect(collection_path, config):
    name = Path(collection_path).name
    if name in _MLX_TESTS and not _HAS_MLX:
        return True  # skip MLX-only suites where MLX is unavailable
    if name in _TORCH_TESTS and not _HAS_TORCH:
        return True
    return False
