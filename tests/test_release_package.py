"""Tests for scripts/release-package.sh, which maps a release tag to what to publish."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "release-package.sh"

# The script runs on the Linux release runner.  On Windows, `bash` resolves to
# WSL's launcher and the script's `python3` may be the Store stub.
pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="release scripts run on Linux runners"
)


def _version(crate: str) -> str:
    out = subprocess.run(
        ["cargo", "metadata", "--no-deps", "--format-version", "1"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return next(p["version"] for p in json.loads(out)["packages"] if p["name"] == crate)


def _run(
    event: str, tag: str, package: str = "", env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(SCRIPT), event, tag, package],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


# (tag prefix, the crate whose version the tag carries, expected output)
RELEASES = [
    pytest.param(
        "batchcorder-v", "batchcorder", "package=batchcorder\ncrates=\n", id="wheel"
    ),
    pytest.param(
        "batchcorder-datafusion-v",
        "batchcorder-datafusion-py",
        "package=batchcorder-datafusion\ncrates=\n",
        id="datafusion-wheel",
    ),
    pytest.param(
        "crates-v",
        "batchcorder-core",
        "package=crates\ncrates=batchcorder-core batchcorder-pyo3\n",
        id="core-and-pyo3",
    ),
    pytest.param(
        "batchcorder-datafusion-crate-v",
        "batchcorder-datafusion",
        "package=batchcorder-datafusion-crate\ncrates=batchcorder-datafusion\n",
        id="provider-crate",
    ),
]


@pytest.mark.parametrize(("prefix", "crate", "expected"), RELEASES)
def test_release_tag_maps_to_what_it_publishes(prefix, crate, expected):
    proc = _run("release", prefix + _version(crate))
    assert (proc.returncode, proc.stdout) == (0, expected), proc.stderr


@pytest.mark.parametrize(("prefix", "crate", "expected"), RELEASES)
def test_dispatch_must_name_the_tags_package(prefix, crate, expected):
    package = expected.splitlines()[0].removeprefix("package=")
    tag = prefix + _version(crate)
    assert _run("workflow_dispatch", tag, package).returncode == 0
    proc = _run("workflow_dispatch", tag, "batchcorder-unrelated")
    assert proc.returncode == 1
    assert f"releases {package}" in proc.stderr


@pytest.mark.parametrize(("prefix", "crate", "expected"), RELEASES)
def test_tag_version_must_match_every_crate(prefix, crate, expected):
    proc = _run("release", prefix + "999.0.0")
    assert proc.returncode == 1
    assert "says 999.0.0" in proc.stderr


def test_unknown_tag_is_rejected():
    proc = _run("release", "something-v1.0.0")
    assert proc.returncode == 1
    assert "names no package" in proc.stderr


def test_tag_version_must_match_the_second_crate(tmp_path):
    # A stand-in cargo whose metadata has pyo3 drifted from core.
    packages = [
        {"name": "batchcorder-core", "version": "1.0.0"},
        {"name": "batchcorder-pyo3", "version": "0.9.0"},
    ]
    cargo = tmp_path / "cargo"
    cargo.write_text(f"#!/bin/sh\necho '{json.dumps({'packages': packages})}'\n")
    cargo.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}"}
    proc = _run("release", "crates-v1.0.0", env=env)
    assert proc.returncode == 1
    assert "crate batchcorder-pyo3 is 0.9.0" in proc.stderr
