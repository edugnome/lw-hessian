"""Documented commands and resources must work from the installed distribution."""

from hashlib import sha256
from importlib.metadata import distribution
from importlib.resources import files
import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    ("module", "action"),
    [
        ("lw_hesse.batch", "--dry-run"),
        ("lw_hesse.archive", "summary"),
        ("lw_hesse.controls", "verify-saved"),
        ("lw_hesse", "batch-summary"),
    ],
)
def test_documented_module_entry_point(module, action, tmp_path):
    result = subprocess.run(
        [sys.executable, "-I", "-m", module, "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    command = module.replace("lw_hesse", "lw-hesse").replace(".", " ")
    assert result.stdout.startswith(f"usage: {command} ")
    assert action in result.stdout


def test_console_entry_and_packaged_protocols():
    from lw_hesse.cli import main

    (entry,) = distribution("lw-hesse").entry_points.select(
        group="console_scripts", name="lw-hesse"
    )
    assert entry.load() is main

    expected = {
        "config/width-study.toml": "23abd157304289e632fdf0782d75b691b6a8b2fb07f8d7461e2d481973317d55",
        "batch/observed_profiles.json": "a75fd6824db406e82c8400a15f97ba796febfe549c0ef2c1eba499f5831c8466",
    }
    for resource, digest in expected.items():
        assert (
            sha256(files("lw_hesse").joinpath(resource).read_bytes()).hexdigest()
            == digest
        )
