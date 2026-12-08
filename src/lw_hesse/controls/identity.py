"""Runtime checks, disk budget and source identity for a new control series."""

import importlib
import platform
import shutil
import sys
from importlib.metadata import version
from pathlib import Path

from .protocol import sha


def runtime_versions(p):
    import torch

    if (
        sys.platform != "linux"
        or platform.machine() != "x86_64"
        or platform.python_implementation() != "CPython"
        or torch.__version__ != p.spec["torch"]
        or torch.version.cuda is not None
    ):
        raise ValueError(
            "fresh study requires pinned CPU torch on CPython/Linux x86_64"
        )
    return {
        "python": platform.python_version(),
        "numpy": version("numpy"),
        "scikit-learn": version("scikit-learn"),
        "scipy": version("scipy"),
        "torch": str(torch.__version__),
    }


def check_space(p, output):
    usage = shutil.disk_usage(output)
    if usage.free < p.spec["resources"]["min_free_mib"] * 2**20:
        raise ValueError("insufficient free disk space")
    used = sum(f.stat().st_size for f in output.rglob("*") if f.is_file())
    if used > p.spec["resources"]["max_added_mib"] * 2**20:
        raise ValueError("output exceeds storage limit")


def code_hashes():
    """Hash the modules used to compute and verify a control run."""
    from ..hessian.operator import measure_block
    from ..hessian.spectrum import spectrum

    module_names = (
        "lw_hesse.controls.fresh",
        "lw_hesse.controls.identity",
        "lw_hesse.controls.verify",
        "lw_hesse.controls.tables",
        "lw_hesse.controls.measure",
        "lw_hesse.controls.probes",
        "lw_hesse.controls.protocol",
        "lw_hesse.controls.scores",
        "lw_hesse.controls.selection",
        "lw_hesse.controls.training",
        measure_block.__module__,
        spectrum.__module__,
    )
    modules = (importlib.import_module(name) for name in module_names)
    return {
        module.__name__: sha(Path(module.__file__).read_bytes()) for module in modules
    }
