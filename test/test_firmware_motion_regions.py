"""Builds and runs the host unit test for the camera's motion box finder (src/motion_regions.cpp)."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _compiler() -> str | None:
    return shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")


@pytest.mark.skipif(_compiler() is None, reason="no C++ compiler on PATH")
def test_motion_regions_host(tmp_path: Path) -> None:
    binary = tmp_path / "motion_regions_test"
    build = subprocess.run(
        [_compiler(), "-std=c++11", "-Wall", "-Wextra", "-Werror", f"-I{ROOT / 'include'}",
         str(ROOT / "src" / "motion_regions.cpp"),
         str(ROOT / "test" / "firmware" / "motion_regions_test.cpp"), "-o", str(binary)],
        capture_output=True, text=True)
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stdout + run.stderr
