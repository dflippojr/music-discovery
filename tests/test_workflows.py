"""Checks on how the workflows wire gate-guard (#104), review-v3 (#126) and the
evaluation gate (#105)."""

import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from musicdiscovery import demo

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
# The one dflippojr/.github commit both guards load, workflow and script alike.
GUARD_SHA = "27bdb76481888567a6c524ebbb19bf4a6c7e7e20"
GUARD_WORKFLOWS = "dflippojr/.github/.github/workflows"
READ_PERMISSIONS = (
    r"^permissions:\n  contents: read\n  issues: read\n  pull-requests: read\n"
)
REVIEW_WORKFLOW = "dflippojr/agent-harness/.github/workflows/review.yml@review-v4"
# The label the owner's review runner registers under (#126).
REVIEW_RUNS_ON = '["self-hosted","Linux","X64","music-discovery-review"]'


def _code(path: Path) -> str:
    """The workflow without comment lines, so a key named in a comment doesn't count."""
    lines = path.read_text(encoding="utf-8").splitlines()
    code = [line for line in lines if not line.lstrip().startswith("#")]
    return "\n".join(code) + "\n"


def _jobs(workflow: str) -> dict[str, str]:
    """Each top-level job's body, keyed by its ID."""
    body = workflow.split("\njobs:\n", 1)[1]
    parts = re.split(r"^  ([\w-]+):\n", body, flags=re.M)
    return dict(zip(parts[1::2], parts[2::2], strict=True))


def test_trusted_gate_guard_runs_from_main_and_runs_no_pull_request_code():
    # Under pull_request a pull request supplies its own judge, so it could
    # swap the guard for a green no-op. pull_request_target reads this caller
    # from main, and the called workflow only fetches the pull request's
    # commits as git objects. Its gate-guard check is the one main requires.
    target = _code(WORKFLOWS / "gate-guard-target.yml")
    header = target.split("\njobs:\n", 1)[0]
    assert re.search(
        r"^on:\n  pull_request_target:\n"
        r"    types: \[opened, synchronize, reopened, edited, labeled, unlabeled, "
        r"closed\]\n",
        header,
        re.M,
    )
    assert "pull_request:" not in target
    assert "workflow_dispatch" not in target
    assert re.search(READ_PERMISSIONS + r"  checks: write\n", header, re.M)
    group = "group: gate-guard-target-${{ github.event.pull_request.head.sha }}"
    assert group in header
    assert "cancel-in-progress: true" in header
    jobs = _jobs(target)
    assert set(jobs) == {"judge"}
    judge = jobs["judge"]
    assert f"    uses: {GUARD_WORKFLOWS}/gate-guard-target.yml@{GUARD_SHA}\n" in judge
    assert f"      guard-ref: {GUARD_SHA}\n" in judge
    for unsafe in (
        "steps:",
        "run:",
        "actions/checkout",
        "secrets",
        "self-hosted",
        "runs-on",
        "github.event.pull_request.title",
        "github.head_ref",
    ):
        assert unsafe not in judge, unsafe


def test_ci_gate_needs_the_pinned_gate_guard_with_owner_only_labels():
    # ci.yml's copy is an early signal inside gate, not the judge: a pull
    # request can rewrite it. It loads the same reviewed script as the trusted
    # guard, and counts only a label the owner applied.
    ci = _code(WORKFLOWS / "ci.yml")
    on = r"^on:\n  push:\n    branches: \[main\]\n  pull_request:\n"
    assert re.search(on, ci, re.M)
    assert "pull_request_target" not in ci
    assert re.search(READ_PERMISSIONS, ci.split("\njobs:\n", 1)[0], re.M)
    jobs = _jobs(ci)
    guard = jobs["gate-guard"]
    assert f"    uses: {GUARD_WORKFLOWS}/gate-guard.yml@{GUARD_SHA}\n" in guard
    assert f"      guard-ref: {GUARD_SHA}\n" in guard
    assert "      require-owner-label-actor: true\n" in guard
    assert "self-hosted" not in guard
    assert "    needs: [test, demo, ui, eval-gate, gate-guard]\n" in jobs["gate"]
    assert "    if: always()\n" in jobs["gate"]


def test_every_dflippojr_github_reference_uses_the_one_guard_sha():
    refs = set()
    for path in WORKFLOWS.glob("*.yml"):
        refs.update(re.findall(r"dflippojr/\.github/\S+@(\S+)", _code(path)))
    assert refs == {GUARD_SHA}


def _encoding_overrides(workflow: str) -> list[str]:
    """Non-comment lines that name PYTHONIOENCODING or PYTHONUTF8 (#127)."""
    named = re.compile(r"PYTHON(?:IOENCODING|UTF8)", re.I)
    lines = (line.strip() for line in workflow.splitlines())
    return [line for line in lines if not line.startswith("#") and named.search(line)]


@pytest.mark.parametrize(
    ("workflow", "passes"),
    [
        ("    env:\n      PYTHONUTF8: 1\n", False),
        ("        run: export PYTHONIOENCODING=utf-8\n", False),
        ('        run: $env:PYTHONUTF8 = "1"\n', False),
        ("      # PYTHONIOENCODING or PYTHONUTF8 here would hide a crash.\n", True),
        ("        run: python -m pytest\n", True),
    ],
)
def test_encoding_check_flags_only_code_that_sets_the_variables(workflow, passes):
    assert (_encoding_overrides(workflow) == []) == passes


def test_no_workflow_sets_pythonioencoding_or_pythonutf8():
    # On Windows the console smoke must keep the runner's default encoding;
    # either variable would hide #28's class of crash (AGENTS.md).
    paths = sorted([*WORKFLOWS.glob("*.yml"), *WORKFLOWS.glob("*.yaml")])
    assert paths, f"no workflows under {WORKFLOWS}"
    found = {
        path.name: lines
        for path in paths
        if (lines := _encoding_overrides(path.read_text(encoding="utf-8")))
    }
    assert not found, found


def test_review_caller_runs_review_v3_only_from_main_on_trusted_triggers():
    # pull_request_target reads this caller from main, and the owner's runner
    # hook permits only this file on main. A pull_request trigger would run a
    # fork's copy of the caller on the self-hosted runner, so it stays out.
    review = _code(WORKFLOWS / "review.yml")
    header = review.split("\njobs:\n", 1)[0]
    assert re.search(
        r"^on:\n  pull_request_target:\n    types: \[opened\]\n  workflow_dispatch:\n",
        header,
        re.M,
    )
    assert "pull_request:" not in review
    # A called workflow can't hold more than its caller grants, so issues: read
    # has to be here for review-v3 to fetch the spec.
    assert re.search(
        r"^permissions:\n  contents: read\n  pull-requests: write\n"
        r"  checks: write\n  issues: read\n",
        header,
        re.M,
    )
    jobs = _jobs(review)
    assert set(jobs) == {"review"}
    job = jobs["review"]
    assert "head.repo.full_name == github.repository" in job
    assert "dependabot[bot]" in job
    assert f"    uses: {REVIEW_WORKFLOW}\n" in job
    assert f"      runs_on: '{REVIEW_RUNS_ON}'\n" in job
    assert "      tooling_ref: review-v4\n" in job
    assert "secrets" not in job


def test_eval_gate_always_reports_and_gate_requires_it():
    # The job runs on every pull request, so gate can require it; the called
    # workflow records "not applicable" only on a push to main (#252).
    ci = _code(WORKFLOWS / "ci.yml")
    job = _jobs(ci)["eval-gate"]
    assert "    uses: ./.github/workflows/eval-gate.yml\n" in job
    assert "    if:" not in job
    assert "eval-gate" in _jobs(ci)["gate"]


def test_eval_gate_workflow_verifies_caches_and_compares_the_archive():
    gate = _code(WORKFLOWS / "eval-gate.yml")
    assert "workflow_call:" in gate
    assert "pull_request" not in gate.split("\njobs:\n", 1)[0]
    assert "runs-on: ubuntu-latest" in gate
    assert "self-hosted" not in gate
    # The key is the archive's documented SHA1; ingest verifies it, and the
    # cache is saved only after ingest succeeded.
    sha1 = "f0df49ffe5f2a6008d7dc83c6915b31835dfe733"
    assert f"FMA_SHA1: {sha1}" in gate
    assert "key: fma-metadata-${{ env.FMA_SHA1 }}" in gate
    assert sha1 in (ROOT / "docs" / "catalog.md").read_text(encoding="utf-8")
    assert "steps.ingest.outcome == 'success'" in gate
    for ranker in ("baseline", "hybrid", "profile", "random", "popular"):
        assert f"--ranker {ranker}" in gate
    assert "python -m musicdiscovery.eval_gate reports/baseline.json" in gate
    assert "name: eval-run" in gate
    # Only a push to main records "not applicable"; no diff or path list
    # decides whether a pull request is gated (#252).
    assert "not applicable" in gate
    assert "git diff" not in gate
    assert "fetch-depth" not in gate


def test_eval_gate_runs_nightly_on_main_through_the_same_workflow():
    nightly = _code(WORKFLOWS / "eval-nightly.yml")
    assert re.search(r"^on:\n  schedule:\n    - cron: ", nightly, re.M)
    assert "pull_request" not in nightly
    job = _jobs(nightly)["eval-gate"]
    assert "    uses: ./.github/workflows/eval-gate.yml\n" in job
    assert "      always: true\n" in job


def _step(workflow: str, name: str) -> str:
    """The body of the step called `name`, up to the next step."""
    for step in re.split(r"^      - ", workflow, flags=re.M)[1:]:
        if re.match(rf"name: {re.escape(name)}\n", step):
            return step
    raise AssertionError(f"no step named {name!r}")


def _step_with_id(workflow: str, step_id: str) -> str:
    """The body of the step whose `id:` is `step_id`, up to the next step."""
    for step in re.split(r"^      - ", workflow, flags=re.M)[1:]:
        if re.search(rf"^        id: {re.escape(step_id)}\n", step, re.M):
            return step
    raise AssertionError(f"no step with id {step_id!r}")


def _script(step: str) -> str:
    """The shell text of a step's `run: |` block."""
    block = step.split("        run: |\n", 1)[1]
    lines = []
    for line in block.splitlines():
        if line.strip() and not line.startswith(" " * 10):
            break
        lines.append(line)
    return textwrap.dedent("\n".join(lines)) + "\n"


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.strip()


def _bash() -> str:
    """A Bash that runs the workflow's scripts as the hosted runner does.

    On Windows that is Git for Windows' Bash, never System32's WSL launcher, which
    a bare `bash` resolves to first. Fails, rather than skips, when there is none.
    """
    if os.name != "nt":
        found = shutil.which("bash")
    else:
        git = shutil.which("git")
        roots = list(Path(git).resolve().parents)[:3] if git else []
        roots.append(Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Git")
        bashes = (root / "bin" / "bash.exe" for root in roots)
        found = next((str(bash) for bash in bashes if bash.is_file()), None)
    assert found, "no usable Bash to run the eval-gate scope step (Git Bash on Windows)"
    return found


def _scope(
    tmp_path: Path,
    changed: str,
    base: str | None = None,
    empty: bool = False,
    **env: str,
):
    """Run the eval-gate scope step on a two-commit repo; return (exit, output, log)."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "README.md").write_text("one\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "base")
    base_sha = _git(repo, "rev-parse", "HEAD")
    target = repo / changed
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("two\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "head")
    if empty:
        base_sha = _git(repo, "rev-parse", "HEAD")
    gate = _code(WORKFLOWS / "eval-gate.yml")
    script = _script(_step_with_id(gate, "scope"))
    output, summary = tmp_path / "output", tmp_path / "summary"
    output.touch()
    summary.touch()
    # The caller's environment keeps PATH and SYSTEMROOT valid on every OS; drop
    # GIT_* so an outer repository can't redirect the diff.
    inherited = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    done = subprocess.run(
        [_bash(), "-e", "-c", script],
        cwd=repo,
        capture_output=True,
        text=True,
        env={
            **inherited,
            "HOME": str(tmp_path),
            "ALWAYS": "false",
            "EVENT": "pull_request",
            "BASE_SHA": base or base_sha,
            # Forward slashes, which Bash reads on Windows too.
            "GITHUB_OUTPUT": output.as_posix(),
            "GITHUB_STEP_SUMMARY": summary.as_posix(),
            **env,
        },
        check=False,
    )
    log = f"exit {done.returncode}\nstdout:\n{done.stdout}\nstderr:\n{done.stderr}"
    return done.returncode, output.read_text(encoding="utf-8"), log


# #252: the gate runs on every pull request whatever it touches, so no path
# list can fail open. Only a push to main, which already passed as a pull
# request, records "not applicable".
@pytest.mark.parametrize(
    "changed",
    [
        "docs/other.md",
        "pyproject.toml",
        "requirements.lock",
        "src/musicdiscovery/jsonfiles.py",
        "src/musicdiscovery/hybrid.py",
    ],
)
def test_eval_gate_scope_runs_on_every_pull_request_whatever_it_touches(
    tmp_path, changed
):
    code, output, log = _scope(tmp_path, changed)
    assert (code, output) == (0, "run=true\n"), log


def test_eval_gate_scope_runs_when_the_diff_is_empty(tmp_path):
    code, output, log = _scope(tmp_path, "docs/other.md", empty=True)
    assert (code, output) == (0, "run=true\n"), log


def test_eval_gate_scope_runs_when_the_diff_cannot_be_computed(tmp_path):
    code, output, log = _scope(tmp_path, "docs/other.md", base="0" * 40)
    assert (code, output) == (0, "run=true\n"), log


@pytest.mark.parametrize(
    "event, always",
    [("schedule", "true"), ("schedule", "false"), ("workflow_dispatch", "false")],
)
def test_eval_gate_scope_runs_nightly_and_on_demand(tmp_path, event, always):
    code, output, log = _scope(tmp_path, "docs/other.md", EVENT=event, ALWAYS=always)
    assert (code, output) == (0, "run=true\n"), log


def test_eval_gate_scope_records_not_applicable_on_a_push_to_main(tmp_path):
    code, output, log = _scope(tmp_path, "src/musicdiscovery/hybrid.py", EVENT="push")
    assert (code, output) == (0, "run=false\n"), log
    summary = (tmp_path / "summary").read_text(encoding="utf-8")
    assert summary.startswith("eval-gate: not applicable"), log


def test_eval_gate_uploads_the_report_even_from_a_hidden_directory():
    gate = _code(WORKFLOWS / "eval-gate.yml")
    step = _step(gate, "Upload the run's report")
    path = re.search(r"^          path: (\S+)$", step, re.M).group(1)
    assert "if: always() && steps.scope.outputs.run == 'true'" in step
    # upload-artifact skips dot-directories unless told otherwise, which is how
    # the first hosted run uploaded nothing.
    if any(part.startswith(".") for part in Path(path).parts):
        assert "          include-hidden-files: true\n" in step
    # A missing report fails the job instead of passing without evidence.
    assert "          if-no-files-found: error\n" in step


# scripts/ci-local.sh is how AGENTS.md says to prove a change, so it must run
# what the test, demo and ui jobs of ci.yml run, in the same order (#137).
CI_LOCAL = ROOT / "scripts" / "ci-local.sh"
LOCAL_JOBS = ("test", "demo", "ui")
SETUP = "one-time setup, listed in the script's header and AGENTS.md"
# Each command of those jobs that ci-local.sh doesn't run, and why.
CI_ONLY = {
    ("test", "actions/checkout"): "CI checks out the commit; locally it's the tree",
    ("test", "actions/setup-python"): "the developer provides Python 3.12",
    ("test", "python -m pip install --require-hashes -r requirements-dev.lock"): SETUP,
    ("test", "python -m pip install --no-deps -e ."): SETUP,
    ("test", "actions/upload-artifact"): "uploads coverage for SonarCloud",
    ("demo", "actions/checkout"): "CI checks out the commit; locally it's the tree",
    ("demo", "actions/setup-python"): "the developer provides Python 3.12",
    ("demo", "actions/setup-node"): "the developer provides Node",
    ("demo", "python -m pip install --require-hashes -r requirements-dev.lock"): SETUP,
    ("demo", "python -m pip install --no-deps -e ."): SETUP,
    ("demo", 'test "$sha" = "$GITHUB_SHA"'): (
        "GITHUB_SHA exists only in CI; the script compares with HEAD instead"
    ),
    ("demo", "npm ci"): SETUP,
    ("demo", "npx playwright install --with-deps chromium"): SETUP,
    ("demo", "actions/upload-artifact"): "uploads coverage for SonarCloud",
    ("ui", "actions/checkout"): "CI checks out the commit; locally it's the tree",
    ("ui", "actions/setup-python"): "the developer provides Python 3.12",
    ("ui", "actions/setup-node"): "the developer provides Node",
    ("ui", "python -m pip install --require-hashes -r requirements-dev.lock"): SETUP,
    ("ui", "python -m pip install --no-deps -e ."): SETUP,
    ("ui", "npm ci"): SETUP,
    ("ui", "npx playwright install --with-deps chromium webkit"): SETUP,
    ("ui", "actions/upload-artifact"): "uploads reports and traces as artifacts",
}


def _ci_commands(job: str) -> list[tuple[str, str]]:
    """(step label, command) for each step of a ci.yml job, in order.

    A `uses:` step is one command, the action without its version. A `run:`
    step is one command per line, after its `env:` assignments as a shell
    writes them.
    """
    body = _jobs(_code(WORKFLOWS / "ci.yml"))[job].split("    steps:\n", 1)[1]
    commands = []
    for step in re.split(r"^      - ", body, flags=re.M)[1:]:
        step = " " * 8 + step
        uses = re.search(r"^        uses: ([^@\s]+)", step, re.M)
        name = re.search(r"^        name: (.+)$", step, re.M)
        label = name.group(1) if name else uses.group(1)
        if uses:
            commands.append((label, uses.group(1)))
            continue
        env = re.search(r"^        env:\n((?:          .*\n)+)", step, re.M)
        prefix = ""
        if env:
            pairs = (line.strip().split(": ", 1) for line in env.group(1).splitlines())
            prefix = "".join(f"{key}={value} " for key, value in pairs)
        run = re.search(r"^        run: (.*)$", step, re.M).group(1)
        lines = _script(step).splitlines() if run == "|" else [run]
        for line in filter(None, (line.strip() for line in lines)):
            # A workflow command annotates the run; a local shell would print
            # it literally, so the script leaves it out.
            commands.append((label, prefix + line.replace("::error::", "")))
    return commands


def _local_commands(job: str) -> list[str]:
    """The command lines of `job_<job>` in ci-local.sh, without the `run` wrapper."""
    script = CI_LOCAL.read_text(encoding="utf-8")
    found = re.search(rf"^job_{job}\(\) {{\n(.*?)^}}\n", script, re.M | re.S)
    assert found, f"scripts/ci-local.sh has no job_{job}"
    lines = (line.strip() for line in found.group(1).splitlines())
    return [line.removeprefix("run ") for line in lines if line and line[0] != "#"]


@pytest.mark.parametrize("job", LOCAL_JOBS)
def test_ci_local_runs_every_command_of_the_ci_job_in_ci_order(job):
    local = _local_commands(job)
    at = 0
    for label, command in _ci_commands(job):
        if (job, command) in CI_ONLY:
            continue
        where = f"scripts/ci-local.sh job_{job}, for ci.yml step {label!r}"
        assert command in local, f"{where}: no line runs {command!r}"
        assert command in local[at:], f"{where}: {command!r} runs out of CI order"
        at = local.index(command, at) + 1


def test_ci_only_names_only_commands_ci_yml_still_runs():
    # A stale entry would let a later step of the same text pass unchecked.
    commands = {(job, c) for job in LOCAL_JOBS for _, c in _ci_commands(job)}
    assert not set(CI_ONLY) - commands, sorted(set(CI_ONLY) - commands)


# #271: CI installs the hashed lock, then the package without its dependencies,
# so every job runs the pinned versions. --require-hashes rejects the hashless
# `-e .`, which is why it is a second call.
LOCK_INSTALLS = {
    "ci.yml": {"test", "demo", "ui"},
    "eval-gate.yml": {"run"},
}
LOCK_OF = {"ci.yml": "requirements-dev.lock", "eval-gate.yml": "requirements.lock"}


def _pip_installs(job: str) -> list[str]:
    return re.findall(r"^\s*(?:run: )?((?:python -m )?pip3? install .*)$", job, re.M)


@pytest.mark.parametrize("workflow", sorted(LOCK_INSTALLS))
def test_every_job_installs_the_hashed_lock_then_the_package_alone(workflow):
    lock = LOCK_OF[workflow]
    jobs = _jobs(_code(WORKFLOWS / workflow))
    installing = {name for name, job in jobs.items() if _pip_installs(job)}
    assert installing == LOCK_INSTALLS[workflow]
    for name in sorted(installing):
        job = jobs[name]
        assert _pip_installs(job) == [
            f"python -m pip install --require-hashes -r {lock}",
            "python -m pip install --no-deps -e .",
        ], name
        # The pip cache follows the file that decides what is installed.
        assert f"cache-dependency-path: {lock}\n" in job, name
    # pwsh, the Windows default, ignores a failed first line of a run block.
    if workflow == "ci.yml":
        step = _step(jobs["test"], "Install package and dev tools from the lock")
        assert "        shell: bash\n" in step


def test_no_workflow_installs_from_the_dependency_ranges():
    for path in sorted(WORKFLOWS.glob("*.yml")):
        for line in _pip_installs(_code(path)):
            assert "--require-hashes" in line or "--no-deps" in line, (path.name, line)


def test_linux_test_leg_fails_when_a_lock_is_out_of_date():
    # It needs PyPI, so it can't be a pytest under pytest-socket. One leg is
    # enough: both legs install the same universal lock.
    step = _step(_code(WORKFLOWS / "ci.yml"), "Check the locks match pyproject.toml")
    assert "        if: runner.os == 'Linux'\n" in step
    assert "        run: bash scripts/lock.sh --check\n" in step
    assert (
        "Check the locks match pyproject.toml"
        in _jobs(_code(WORKFLOWS / "ci.yml"))["test"]
    )


def _stamp_repo(repo: Path, tracked_change: bool, untracked: str | None) -> str:
    """A one-commit checkout of the package, then the given changes; return HEAD."""
    package = repo / "src" / "musicdiscovery"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (repo / "README.md").write_text("one\n", encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "base")
    head = _git(repo, "rev-parse", "HEAD")
    if tracked_change:
        (repo / "README.md").write_text("two\n", encoding="utf-8")
    if untracked:
        (repo / untracked).parent.mkdir(parents=True, exist_ok=True)
        (repo / untracked).write_text("new\n", encoding="utf-8")
    return head


def _run_stamp_check(repo: Path, sha: str) -> tuple[int, str]:
    """Run job_demo's stamp check in `repo`, with a bundle stamped `sha`."""
    script = CI_LOCAL.read_text(encoding="utf-8")
    body = re.search(r"^job_demo\(\) \{\n(.*?)^\}\n", script, re.M | re.S).group(1)
    lines = body.splitlines()
    starts = [i for i, line in enumerate(lines) if line.strip().startswith("sha=")]
    assert starts, "scripts/ci-local.sh job_demo has no stamp check"
    start = starts[0]
    end = next(i for i, line in enumerate(lines) if "test:parity" in line)
    check = textwrap.dedent("\n".join(lines[start:end])) + "\n"
    bundle = repo / ".demo-fixture"
    bundle.mkdir(exist_ok=True)
    (bundle / "SOURCE.json").write_text(json.dumps({"sha": sha}), encoding="utf-8")
    inherited = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    # The interpreter running the tests answers to `python`, as .venv's does.
    path = os.pathsep.join([str(Path(sys.executable).parent), inherited["PATH"]])
    done = subprocess.run(
        [_bash(), "-e", "-c", check],
        cwd=repo,
        capture_output=True,
        text=True,
        env={**inherited, "HOME": str(repo.parent), "PATH": path},
        check=False,
    )
    return done.returncode, f"exit {done.returncode}\n{done.stdout}{done.stderr}"


def _stamp_check(
    tmp_path: Path,
    stamp: str,
    tracked_change: bool,
    untracked: bool,
    untracked_path: str = "new.txt",
):
    """Run job_demo's stamp check on a one-commit repo; return (exit, log)."""
    repo = tmp_path / "repo"
    head = _stamp_repo(repo, tracked_change, untracked_path if untracked else None)
    return _run_stamp_check(repo, stamp.replace("HEAD", head))


@pytest.mark.parametrize(
    ("stamp", "tracked_change", "untracked", "passes"),
    [
        ("HEAD", False, False, True),
        ("HEAD", False, True, True),
        ("HEAD-dirty", True, False, True),
        ("HEAD", True, False, False),
        ("HEAD-dirty", False, False, False),
        ("0" * 40, False, False, False),
    ],
)
def test_ci_local_stamp_check_wants_head_dirty_only_for_tracked_or_source_changes(
    tmp_path, stamp, tracked_change, untracked, passes
):
    code, log = _stamp_check(tmp_path, stamp, tracked_change, untracked)
    assert (code == 0) == passes, log


@pytest.mark.parametrize(
    ("stamp", "untracked_path", "passes"),
    [
        # A new module that is not `git add`ed yet makes the work tree -dirty (#149).
        ("HEAD-dirty", "src/musicdiscovery/new_module.py", True),
        ("HEAD-dirty", "scripts/vendor-into-site/new.sh", True),
        ("HEAD", "src/musicdiscovery/new_module.py", False),
        ("0" * 40 + "-dirty", "src/musicdiscovery/new_module.py", False),
    ],
)
def test_ci_local_stamp_check_counts_untracked_files_under_source_paths(
    tmp_path, stamp, untracked_path, passes
):
    code, log = _stamp_check(tmp_path, stamp, False, True, untracked_path)
    assert (code == 0) == passes, log


@pytest.mark.parametrize(
    ("tracked_change", "untracked"),
    [
        (False, None),
        (True, None),
        (False, "src/musicdiscovery/new_module.py"),
        (False, "scripts/vendor-into-site/new.sh"),
        (False, "notes.txt"),
    ],
    ids=[
        "clean",
        "tracked-change",
        "untracked-package",
        "untracked-vendor-script",
        "untracked-elsewhere",
    ],
)
def test_ci_local_stamp_check_agrees_with_build_source(
    tmp_path, monkeypatch, tracked_change, untracked
):
    """The local check and build_source() stamp each work-tree state alike (#149)."""
    repo = tmp_path / "repo"
    head = _stamp_repo(repo, tracked_change, untracked)
    package = repo / "src" / "musicdiscovery"
    monkeypatch.setattr(demo, "__file__", str(package / "demo.py"))
    exported = demo.build_source()["sha"]
    other = head if exported != head else head + demo.DIRTY_SUFFIX
    code, log = _run_stamp_check(repo, exported)
    assert code == 0, log
    code, log = _run_stamp_check(repo, other)
    assert code == 1 and "is not stamped" in log, log


def _ci_local_ui(tmp_path: Path, handle: bool, test_ui_exit: int):
    """Run `ci-local.sh ui` with a stub npm; return (exit, npm calls, output, tree).

    With `handle`, another UI instance owns the checkout's handle before the job
    starts, as a developer's `npm run ui:start` or another agent's run would (#148).
    """
    tree = tmp_path / "tree"
    (tree / "scripts").mkdir(parents=True)
    shutil.copy(CI_LOCAL, tree / "scripts" / "ci-local.sh")
    if handle:
        (tree / "data" / "ui-testing").mkdir(parents=True)
        (tree / "data" / "ui-testing" / "instance.json").write_text(
            json.dumps({"instance": "run-0123456789abcdef"}), encoding="utf-8"
        )
    stub = tmp_path / "bin"
    stub.mkdir()
    # Like Playwright's webServer, the stub suite fails when it cannot start.
    (stub / "npm").write_text(
        '#!/usr/bin/env bash\necho "$*" >> "$NPM_LOG"\n'
        'case "$*" in "run test:ui"*) exit "$TEST_UI_EXIT" ;; esac\n',
        encoding="utf-8",
    )
    (stub / "npm").chmod(0o755)
    calls = tmp_path / "npm.log"
    calls.touch()
    inherited = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    done = subprocess.run(
        [_bash(), (tree / "scripts" / "ci-local.sh").as_posix(), "ui"],
        capture_output=True,
        text=True,
        env={
            **inherited,
            "PATH": os.pathsep.join([str(stub), inherited["PATH"]]),
            "NPM_LOG": calls.as_posix(),
            "TEST_UI_EXIT": str(test_ui_exit),
        },
        check=False,
    )
    output = f"exit {done.returncode}\n{done.stdout}{done.stderr}"
    return done.returncode, calls.read_text().splitlines(), output, tree


def test_ci_local_ui_leaves_an_instance_it_did_not_start_running(tmp_path):
    # The trap must never stop an instance the job did not start (#148).
    code, calls, output, tree = _ci_local_ui(tmp_path, handle=True, test_ui_exit=1)
    assert code != 0, output
    assert not any("ui:stop" in call for call in calls), output
    assert "run-0123456789abcdef owns data/ui-testing/instance.json" in output
    assert (tree / "data" / "ui-testing" / "instance.json").exists()


@pytest.mark.parametrize("test_ui_exit", [0, 1], ids=["suite-passes", "suite-fails"])
def test_ci_local_ui_stops_its_own_instance(tmp_path, test_ui_exit):
    code, calls, output, _ = _ci_local_ui(tmp_path, False, test_ui_exit)
    assert (code == 0) == (test_ui_exit == 0), output
    assert calls == ["run test:ui -- --workers=1", "run ui:stop"], output
