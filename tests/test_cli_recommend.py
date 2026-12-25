"""One `recommend` journey through the CLI for every catalog-only ranker."""

import json

import pytest
from catalog_factory import make_frame

from musicdiscovery.cli import main
from musicdiscovery.evaluation import RANKERS

SEEDS = (100, 101)
NAMES = ["baseline", "hybrid", "profile", "profile-diverse"]


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("recommend")
    out = root / "catalog"
    out.mkdir()
    make_frame().to_parquet(out / "catalog.parquet", index=False)
    return root


def recommend(data_dir, capsys, name, *extra):
    argv = ["recommend", "--data-dir", str(data_dir), "--ranker", name]
    for seed in SEEDS:
        argv += ["--seed", str(seed)]
    assert main([*argv, "-k", "5", "--json", *extra]) == 0
    return json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("extra", [[], ["--json"]])
def test_unknown_artist_is_not_printed_as_nan(tmp_path, capsys, extra):
    frame = make_frame(per_genre=100)
    frame.loc[frame["track_id"] % 25 == 3, "artist"] = None
    (tmp_path / "catalog").mkdir()
    frame.to_parquet(tmp_path / "catalog" / "catalog.parquet", index=False)
    argv = ["recommend", "--data-dir", str(tmp_path), "--seed", "100", "-k", "299"]
    assert main([*argv, *extra]) == 0
    out = capsys.readouterr().out
    assert '"artist": "nan"' not in out and ". nan - " not in out
    assert out.count("Unknown artist") == 12  # the tracks blanked above


# The same names as BLANK_ARTISTS in tests/demo/browser.test.mjs. Python and
# JavaScript disagree on U+001C to U+001F, U+0085 and U+FEFF as white space.
@pytest.mark.parametrize(
    ("artist", "shown"),
    [
        (None, "Unknown artist"),
        ("", "Unknown artist"),
        ("   ", "Unknown artist"),
        ("\t\n\u00a0\u3000", "Unknown artist"),
        ("\x1c\x1f\x85", "Unknown artist"),
        ("\ufeff", "\ufeff"),
        (" artist0 ", " artist0 "),
    ],
)
def test_a_blank_artist_is_shown_as_unknown(tmp_path, capsys, artist, shown):
    frame = make_frame(per_genre=5)
    frame["artist"] = artist
    (tmp_path / "catalog").mkdir()
    frame.to_parquet(tmp_path / "catalog" / "catalog.parquet", index=False)
    results = recommend(tmp_path, capsys, "baseline")
    assert [r["artist"] for r in results] == [shown] * 5


def test_recommend_reads_a_data_dir_outside_the_working_directory(
    tmp_path, capsys, monkeypatch
):
    # --data-dir is not confined (docs/evaluation.md): it may be anywhere.
    data = tmp_path / "data"
    (data / "catalog").mkdir(parents=True)
    make_frame().to_parquet(data / "catalog" / "catalog.parquet", index=False)
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    assert len(recommend(data, capsys, "baseline")) == 5


@pytest.mark.parametrize("name", NAMES)
def test_recommend_every_ranker(data_dir, capsys, name):
    assert name in RANKERS
    results = recommend(data_dir, capsys, name)
    assert len(results) == 5
    assert not {r["track_id"] for r in results} & set(SEEDS)
    assert all(r["explanations"] for r in results)

    kept = recommend(data_dir, capsys, name, "--exclude-seed-artist")
    assert len(kept) == 5
    assert all(r["artist"] not in {"artist0", "artist1"} for r in kept)
