"""The installed entry points work outside the source directory."""
import importlib
from importlib.resources import files
from pathlib import Path
import subprocess
import sys

import pytest

from gritic_phylogicndt.cli import build_parser


TOOLS = ["Cluster", "BuildTree", "CellPopulation", "GrowthKinetics",
         "PhylogicSim", "Timing", "SinglePatientTiming", "LeagueModel"]


@pytest.mark.parametrize("tool", TOOLS)
def test_tool_help_and_import(tool, tmp_path):
    result = subprocess.run([sys.executable, "-m", "gritic_phylogicndt", tool, "--help"],
                            cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout
    assert not list(tmp_path.iterdir())
    args = build_parser().parse_args([tool])
    module, function = args.func.split(":")
    assert module.startswith("gritic_phylogicndt.")
    assert callable(getattr(importlib.import_module(module), function))


def test_import_has_no_cli_or_logging_side_effects(tmp_path):
    code = "import logging; handler = logging.NullHandler(); logging.root.addHandler(handler); import gritic_phylogicndt.cli; assert handler in logging.root.handlers"
    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert not list(tmp_path.iterdir())


def test_console_entry_point_without_arguments(tmp_path):
    command = Path(sys.executable).parent / "gritic-phylogicndt"
    result = subprocess.run([str(command)], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "Choose a tool" in result.stdout
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("package,resource", [
    ("gritic_phylogicndt.data", "supplement_data/Blacklist_SNVs.txt"),
    ("gritic_phylogicndt.data", "supplement_data/Driver_genes_v1.0.txt"),
    ("gritic_phylogicndt.data", "supplement_data/cytoBand.txt"),
    ("gritic_phylogicndt.output", "report_template.html_"),
    ("gritic_phylogicndt.output", "timing_report_template.html_"),
    ("gritic_phylogicndt.utils", "rdata_extractor.R"),
])
def test_installed_resources(package, resource):
    assert files(package).joinpath(resource).read_text()
