"""Check the installed CLI contract without datasets or audio."""

import argparse
import shutil
import subprocess
import sysconfig
from importlib.metadata import version

import pytest

from musicdiscovery import cli
from musicdiscovery.cli import main


def test_installed_version():
    # Not next to sys.executable: a Windows install outside a venv puts it in Scripts.
    script = shutil.which("musicdiscovery", path=sysconfig.get_path("scripts"))
    assert script is not None
    result = subprocess.run(
        [script, "--version"], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == version("musicdiscovery")
    assert result.stderr == ""


@pytest.mark.parametrize("argv", [[], ["--help"], ["ingest", "--help"]])
def test_help(argv, capsys):
    if argv:
        with pytest.raises(SystemExit) as exc:
            main(argv)
        assert exc.value.code == 0
    else:
        assert main(argv) == 0
    assert "usage: musicdiscovery" in capsys.readouterr().out


@pytest.mark.parametrize("argv", [["unknown"], ["ingest", "--unknown"]])
def test_invalid_arguments(argv, capsys):
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2
    assert "error:" in capsys.readouterr().err


def _subcommand_names(parser: argparse.ArgumentParser) -> set[str]:
    # argparse keeps no public list of subcommands, so read the action it uses.
    (subparsers,) = (
        action
        for action in parser._actions
        if isinstance(action, argparse._SubParsersAction)
    )
    return set(subparsers.choices)


def test_every_subcommand_has_a_handler_and_every_handler_a_subcommand():
    commands = _subcommand_names(cli.build_parser())
    assert commands - set(cli.COMMANDS) == set(), "subcommands without a handler"
    assert set(cli.COMMANDS) - commands == set(), "handlers without a subcommand"
