"""The hashed dependency locks (#253), checked offline.

`bash scripts/lock.sh --check` is the freshness check: it recompiles from PyPI,
so it cannot run under pytest-socket. These tests check what needs no network:
each lock holds only hashed `name==version` pins, the dev lock keeps the
runtime lock's pins, and every dependency `pyproject.toml` names is pinned.
"""

import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LOCKS = ("requirements.lock", "requirements-dev.lock")
PIN = re.compile(
    r"^(?P<name>[A-Za-z0-9._-]+)==(?P<version>[^\s;@\\]+)( ; [^:/@\\]+)? \\$"
)
HASH = re.compile(r"^\s+--hash=sha256:[0-9a-f]{64}(?P<more> \\)?$")


def canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def pins(text: str, label: str = "lock") -> dict[str, str]:
    """`{name: version}` for a lock's text; raises ValueError on any other line.

    Every pin must be followed by at least one hash, and a hash line may only
    continue a pin or the hash before it.
    """
    found: dict[str, str] = {}
    expecting_hash = False  # the line before ended with a continuation
    after_pin = False  # at least one hash has followed the current pin
    for number, line in enumerate(text.splitlines(), 1):
        if expecting_hash:
            match = HASH.match(line)
            if not match:
                raise ValueError(f"{label}:{number}: expected a --hash line: {line!r}")
            after_pin = True
            expecting_hash = bool(match["more"])
            continue
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        match = PIN.match(line)
        if not match:
            raise ValueError(
                f"{label}:{number}: not a hashed name==version pin: {line!r}"
            )
        found[canonical(match["name"])] = match["version"]
        expecting_hash, after_pin = True, False
    if expecting_hash or (found and not after_pin):
        raise ValueError(f"{label}: the last pin has no hash")
    return found


def requirement_names(requirements: list[str]) -> set[str]:
    return {
        canonical(re.split(r"[\s<>=!~;\[]", r, maxsplit=1)[0]) for r in requirements
    }


@pytest.fixture(scope="module")
def project():
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]


@pytest.fixture(scope="module")
def locked():
    return {
        lock: pins((ROOT / lock).read_text(encoding="utf-8"), lock) for lock in LOCKS
    }


@pytest.mark.parametrize("lock", LOCKS)
def test_every_line_of_a_lock_is_a_hashed_pin_or_a_comment(locked, lock):
    assert locked[lock]


def test_the_runtime_lock_pins_every_runtime_dependency(project, locked):
    assert requirement_names(project["dependencies"]) <= set(
        locked["requirements.lock"]
    )


def test_the_dev_lock_pins_every_runtime_and_dev_dependency(project, locked):
    wanted = requirement_names(project["dependencies"])
    wanted |= requirement_names(project["optional-dependencies"]["dev"])
    assert wanted <= set(locked["requirements-dev.lock"])
    assert "uv" in wanted  # lock.sh runs from a dev install


def test_the_dev_lock_keeps_the_runtime_pins(locked):
    runtime, dev = locked["requirements.lock"], locked["requirements-dev.lock"]
    assert {name: dev.get(name) for name in runtime} == runtime


def test_the_audio_extra_is_left_out(project, locked):
    audio_only = requirement_names(project["optional-dependencies"]["audio"])
    audio_only -= requirement_names(project["optional-dependencies"]["dev"])
    for lock in LOCKS:
        assert not audio_only & set(locked[lock]), lock


SHA = "--hash=sha256:" + "0" * 64


@pytest.mark.parametrize(
    "text",
    [
        "--index-url https://example.org/simple\n",
        "-r other.txt\n",
        "numpy>=2 \\\n    " + SHA + "\n",
        "numpy @ https://example.org/numpy.whl \\\n    " + SHA + "\n",
        "numpy==2.0\n",
        "numpy==2.0 \\\n",
        "numpy==2.0 \\\n# a comment\n",
        "numpy==2.0 \\\n    --hash=sha256:abc\n",
        "numpy==2.0 \\\n    " + SHA + " \\\n",
        "    " + SHA + "\n",
    ],
    ids=[
        "index",
        "include",
        "range",
        "url",
        "no-hash",
        "dangling",
        "comment-for-hash",
        "short-hash",
        "dangling-hash",
        "orphan-hash",
    ],
)
def test_pins_rejects_anything_but_hashed_pins(text):
    with pytest.raises(ValueError):
        pins(text)


def test_pins_reads_markers_and_several_hashes():
    text = (
        "# header\n"
        "colorama==0.4.6 ; sys_platform == 'win32' \\\n    "
        + SHA
        + " \\\n    "
        + SHA
        + "\n"
        "Typing_Extensions==4.16.0 \\\n    " + SHA + "\n"
    )
    assert pins(text) == {"colorama": "0.4.6", "typing-extensions": "4.16.0"}
