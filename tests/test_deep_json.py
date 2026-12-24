"""JSON nested too deep to parse is one error line in every command (#88, #289).

`json.loads` raises RecursionError for it, which is not a ValueError, so a reader
that catches only ValueError prints a traceback.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from catalog_factory import make_frame

from musicdiscovery import eval_gate, profile_training, tuning
from musicdiscovery.catalog import Catalog
from musicdiscovery.cli import main
from musicdiscovery.evaluation import (
    EvaluationError,
    catalog_version,
    load_profiles,
    load_queries,
)
from musicdiscovery.ingest import _cached_result

DEEP = "[" * 200_000 + "]" * 200_000


@pytest.fixture(autouse=True)
def in_tmp_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize(
    ("load", "what"),
    [
        (load_queries, "queries at"),
        (load_profiles, "profiles at"),
        (catalog_version, "ingest manifest"),
    ],
    ids=["queries", "profiles", "manifest"],
)
def test_deep_json_is_one_error(load, what):
    path, catalog = Path("deep.json"), Catalog(make_frame())
    path.write_text(DEEP)
    with pytest.raises(EvaluationError, match=f"cannot read {what}"):
        load(path, catalog)


def test_deep_manifest_is_not_trusted(tmp_path):
    manifest = tmp_path / "catalog.json"
    manifest.write_text(DEEP)
    assert _cached_result(manifest, tmp_path / "catalog.parquet", "sha") is None


@pytest.fixture
def checkout():
    """A catalog and a deep file for every kind of JSON the commands read."""
    Path("data/catalog").mkdir(parents=True)
    make_frame(per_genre=100).to_parquet("data/catalog/catalog.parquet", index=False)
    Path("deep.json").write_text(DEEP)
    Path("ratings").mkdir()
    Path("ratings/deep.json").write_text(DEEP)
    np.savez(
        "deep.npz", track_ids=np.array([100]), vectors=np.eye(1), meta=np.array(DEEP)
    )


COMMANDS = {
    "evaluate-queries": (main, ["evaluate", "--queries", "deep.json"]),
    "evaluate-profiles": (
        main,
        ["evaluate", "--benchmark", "profiles", "--profiles", "deep.json"],
    ),
    "analyze-study": (main, ["analyze-study", "ratings"]),
    "feedback-report": (main, ["feedback-report", "deep.json"]),
    "recommend-vectors": (
        main,
        "recommend --seed 100 --ranker audio-embedding --vectors deep.npz".split(),
    ),
    "eval-gate": (eval_gate.main, ["deep.json", "deep.json"]),
    "tune": (tuning.main, ["--queries", "deep.json"]),
    "train": (profile_training.main, ["--profiles", "deep.json"]),
}


@pytest.mark.parametrize("name", COMMANDS)
def test_every_command_reports_a_deep_file_in_words(checkout, capsys, name):
    command, argv = COMMANDS[name]
    assert command(argv) == 1
    assert capsys.readouterr().err.strip()


@pytest.mark.parametrize("what", ["queries", "profiles"])
def test_generating_over_a_deep_file_replaces_it(checkout, capsys, what):
    # As for any other unreadable file: no catalog size to protect, so it is replaced.
    argv = ["evaluate", f"--generate-{what}", f"--{what}", "deep.json"]
    assert main(argv) == 0
    assert capsys.readouterr().err == ""
    assert json.loads(Path("deep.json").read_text())["catalog_tracks"] == 300
