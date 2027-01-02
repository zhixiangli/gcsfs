"""Shared Helm chart rendering and validation tests across macrobenchmark charts."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

WORKLOADS_DIR = Path(__file__).resolve().parents[1] / "workloads"
ADK_CHART = WORKLOADS_DIR / "adk-agent" / "helm_chart"
LIGHTNING_CHART = WORKLOADS_DIR / "hf-datasets-pytorch-lightning" / "helm_chart"
RAY_CHART = WORKLOADS_DIR / "ray-data-ray-train-pytorch" / "helm_chart"
TORCHTITAN_CHART = WORKLOADS_DIR / "torchtitan" / "helm_chart"


def _helm_bin() -> str:
    helm_bin = shutil.which("helm") or os.environ.get("HELM_BIN", "")
    if not helm_bin or not os.path.isfile(helm_bin):
        pytest.skip("helm binary not available")
    return helm_bin


@pytest.mark.parametrize(
    "chart_dir",
    [ADK_CHART, LIGHTNING_CHART, RAY_CHART, TORCHTITAN_CHART],
    ids=["adk", "lightning", "ray", "torchtitan"],
)
def test_helm_ignores_pycache_entries(chart_dir: Path, tmp_path: Path):
    """Transient Python bytecode files in ``__pycache__`` must not break chart loading."""
    helm_bin = _helm_bin()
    copied = tmp_path / chart_dir.parent.name
    shutil.copytree(
        chart_dir, copied, symlinks=False, ignore=shutil.ignore_patterns("__pycache__")
    )
    pycache = copied / "__pycache__"
    pycache.mkdir()
    (pycache / "mod.cpython-314.pyc.999999").symlink_to(tmp_path / "missing")
    values_file = str(copied / "values_base.yaml")
    env = {"PATH": os.environ.get("PATH", ""), "KUBECONFIG": os.devnull}

    def _run(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [helm_bin, *args], capture_output=True, text=True, timeout=60, env=env
        )

    lint_proc = _run("lint", str(copied), "-f", values_file)
    assert lint_proc.returncode == 0, lint_proc.stdout + lint_proc.stderr
    assert "0 chart(s) failed" in lint_proc.stdout
    render_proc = _run("template", "test-rel", str(copied), "-f", values_file)
    assert render_proc.returncode == 0, render_proc.stdout + render_proc.stderr
    assert "__pycache__" not in lint_proc.stderr
    assert "__pycache__" not in render_proc.stderr
