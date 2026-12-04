"""Build and call the C++ fused normalize op."""

import os
import subprocess
import sys
from functools import cache
from pathlib import Path

import torch

from infer_kit.model import IMAGENET_MEAN, IMAGENET_STD, NORMALIZE

SOURCE = Path(__file__).parent / "csrc" / "normalize.cpp"


def _add_venv_bin_to_path() -> None:
    """Let cpp_extension find the pip ninja when the venv is not activated."""
    bin_dir = str(Path(sys.executable).parent)
    if bin_dir not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")


def toolchain_ready() -> bool:
    """Return True when a working C++ compiler and ninja exist."""
    from torch.utils.cpp_extension import is_ninja_available

    _add_venv_bin_to_path()
    try:
        compiler = subprocess.run(["c++", "--version"], capture_output=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return compiler.returncode == 0 and is_ninja_available()


@cache
def load():
    """Compile the extension on first use; TORCH_EXTENSIONS_DIR sets the build cache."""
    from torch.utils.cpp_extension import load as load_extension

    _add_venv_bin_to_path()
    return load_extension(
        name="infer_kit_normalize",
        sources=[str(SOURCE)],
        extra_cflags=["-O3"],
        verbose=False,
    )


def normalize_python(image: torch.Tensor) -> torch.Tensor:
    """Reference version: the torchvision steps that the service runs."""
    return NORMALIZE(image)


def normalize_cpp(image: torch.Tensor) -> torch.Tensor:
    """Fused version: uint8 CHW or NCHW to normalized float32 in one pass."""
    return load().fused_normalize(image, IMAGENET_MEAN, IMAGENET_STD)
