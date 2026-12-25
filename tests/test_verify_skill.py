"""Guard the verify skill's doctor checks and its cleanup after a failed drive."""

import contextlib
import importlib.util
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import psutil
import pytest
from playwright_config import load_playwright_config

SCRIPTS = Path(__file__).resolve().parents[1] / ".claude/skills/verify/scripts"


def load(name):
    spec = importlib.util.spec_from_file_location(
        f"verify_{name}", SCRIPTS / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


doctor = load("doctor")
verify = load("verify")

CATALOG = {
    "ids": [100, 101],
    "titles": ["Synthetic track 100", "Synthetic track 101"],
    "artists": ["artist0", "artist1"],
    "licenses": ["/synthetic/license"],
}
SOURCES = {"sources": ["/synthetic/track/100", "/synthetic/track/101"]}


@pytest.fixture
def serve():
    servers = []

    def start(routes):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path not in routes:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(routes[self.path]).encode())

            def log_message(self, format, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        ).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_port}"

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def healthy_routes():
    return {
        "/__ui_health": {"instance": "run-0123456789abcdef"},
        "/catalog.json": CATALOG,
        "/sources.json": SOURCES,
    }


def by_name(checks):
    return {check.name: check for check in checks}


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def test_doctor_passes_a_healthy_synthetic_instance(serve, monkeypatch, capsys):
    url = serve(healthy_routes())
    checks = doctor.run_checks(url, "run-0123456789abcdef")
    assert all(check.ok for check in checks), [str(check) for check in checks]
    monkeypatch.setattr(doctor, "handle_instance", lambda: "run-0123456789abcdef")
    assert doctor.main(["--url", url]) == 0
    assert capsys.readouterr().out.count("PASS ") == 4


def test_doctor_fails_when_not_ready(monkeypatch, capsys):
    def refuse(url):
        raise URLError(ConnectionRefusedError("refused"))

    monkeypatch.setattr(doctor, "fetch_json", refuse)
    url = f"http://127.0.0.1:{free_port()}"
    checks = by_name(doctor.run_checks(url, "run-0123456789abcdef"))
    assert not checks["ready"].ok
    assert not checks["loopback"].ok
    assert doctor.main(["--url", url, "--instance", "run-0123456789abcdef"]) == 1
    assert "FAIL ready" in capsys.readouterr().out


def test_doctor_fails_on_another_instance(serve):
    url = serve(healthy_routes())
    check = by_name(doctor.run_checks(url, "run-ffffffffffffffff"))["ready"]
    assert not check.ok and "expected run-ffffffffffffffff" in check.detail


def test_doctor_fails_on_non_loopback_listener(serve):
    url = serve(healthy_routes())
    checks = by_name(doctor.run_checks(url, listeners=lambda port: ["0.0.0.0"]))
    assert not checks["loopback"].ok and "0.0.0.0" in checks["loopback"].detail
    remote = doctor.check_loopback("http://192.0.2.1:4173", lambda port: [])
    assert not remote.ok


@pytest.mark.parametrize(
    "routes",
    [
        {"/catalog.json": CATALOG},
        {
            "/catalog.json": {**CATALOG, "titles": ["Real song"]},
            "/sources.json": SOURCES,
        },
        {
            "/catalog.json": {**CATALOG, "licenses": ["https://example.org/license"]},
            "/sources.json": SOURCES,
        },
    ],
    ids=["missing", "non-synthetic", "external-link"],
)
def test_doctor_fails_without_synthetic_seed(serve, routes):
    url = serve({"/__ui_health": {"instance": "run-0123456789abcdef"}, **routes})
    assert not by_name(doctor.run_checks(url))["seed"].ok


def test_doctor_fails_on_external_configuration(serve, monkeypatch):
    monkeypatch.setenv("FMA_TOKEN", "synthetic-forbidden-value")
    check = by_name(doctor.run_checks(serve(healthy_routes())))["environment"]
    assert not check.ok and "FMA_TOKEN" in check.detail


@pytest.mark.skipif(shutil.which("node") is None, reason="launcher needs Node")
def test_cleanup_after_failed_drive_leaves_nothing_running(tmp_path, capsys):
    handle = verify.ROOT / "data/ui-testing/instance.json"
    if handle.exists():
        pytest.skip("another UI instance owns this checkout's handle")
    port = free_port()
    started = []

    def failing_drive(run):
        # A stand-in browser the drive step owns, recorded like the real one.
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
        started.append(child)
        run.state["drive"].append(verify.identity(child.pid))
        raise verify.StepFailed("deliberate drive failure")

    argv = ["--port", str(port), "--out", str(tmp_path)]
    assert verify.main(argv, drive=failing_drive) == 1
    capsys.readouterr()
    (evidence,) = tmp_path.iterdir()
    summary = (evidence / "summary.md").read_text(encoding="utf-8")
    assert "| launch | pass |" in summary and "| doctor | pass |" in summary
    assert "| drive | FAIL | deliberate drive failure |" in summary
    assert "| cleanup | pass |" in summary
    state = json.loads((evidence / "launch.json").read_text(encoding="utf-8"))
    assert "token" not in json.dumps(state)
    for owned in state["launcher"] + state["drive"]:
        assert not verify.alive(owned)
    assert started[0].wait(timeout=5) is not None
    assert not doctor.listening_addresses(port)
    assert not handle.exists()
    assert not (verify.ROOT / state["instance_dir"]).exists()


@pytest.mark.parametrize(
    ("ui_port", "argv", "url"),
    [
        (None, [], "http://127.0.0.1:4173"),
        ("4180", [], "http://127.0.0.1:4180"),
        ("not-a-port", ["--url", "http://127.0.0.1:4190"], "http://127.0.0.1:4190"),
    ],
    ids=["default", "variable", "explicit-url-wins"],
)
def test_doctor_default_url_follows_ui_port(monkeypatch, ui_port, argv, url):
    if ui_port is None:
        monkeypatch.delenv("UI_PORT", raising=False)
    else:
        monkeypatch.setenv("UI_PORT", ui_port)
    checked = []
    monkeypatch.setattr(
        doctor, "run_checks", lambda base, _: checked.append(base) or []
    )
    assert doctor.main([*argv, "--instance", "run-0123456789abcdef"]) == 0
    assert checked == [url]


@pytest.mark.parametrize("module", [doctor, verify], ids=["doctor", "verify"])
@pytest.mark.parametrize("raw", ["abc"])
def test_verify_skill_refuses_bad_ui_port(monkeypatch, capsys, tmp_path, module, raw):
    monkeypatch.setenv("UI_PORT", raw)
    argv = ["--out", str(tmp_path)] if module is verify else []
    with pytest.raises(SystemExit) as exit_info:
        module.main(argv)
    assert exit_info.value.code == 2
    assert "UI_PORT must be a whole number" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())  # no evidence folder, nothing launched


@pytest.mark.parametrize(
    ("ui_port", "argv", "port"),
    [(None, [], 4173), ("4180", [], 4180), ("not-a-port", ["--port", "4190"], 4190)],
    ids=["default", "variable", "explicit-port-wins"],
)
def test_verify_default_port_follows_ui_port(
    monkeypatch, capsys, tmp_path, ui_port, argv, port
):
    if ui_port is None:
        monkeypatch.delenv("UI_PORT", raising=False)
    else:
        monkeypatch.setenv("UI_PORT", ui_port)
    ports = []

    class Recorded:
        def __init__(self, evidence, port, feature):
            self.evidence = evidence
            ports.append(port)

        def execute(self, drive):
            (self.evidence / "summary.md").write_text("ok", encoding="utf-8")
            return True

    monkeypatch.setattr(verify, "Run", Recorded)
    assert verify.main([*argv, "--out", str(tmp_path)]) == 0
    capsys.readouterr()
    assert ports == [port]


@pytest.mark.parametrize("raw", ["0"])
def test_verify_refuses_a_bad_port_flag_before_any_run(
    monkeypatch, capsys, tmp_path, raw
):
    # --port 0 used to start a real run; the flag takes the UI_PORT rule (#154).
    monkeypatch.setattr(verify, "Run", lambda *args: pytest.fail("a run started"))
    with pytest.raises(SystemExit) as exit_info:
        verify.main(["--port", raw, "--out", str(tmp_path)])
    assert exit_info.value.code == 2
    assert (
        "argument --port: must be a whole number from 1024 to 65535"
        in capsys.readouterr().err
    )
    assert not list(tmp_path.iterdir())  # no evidence folder was made


@pytest.mark.parametrize(
    ("env", "url"),
    [
        ({}, "http://127.0.0.1:4173"),
        ({"UI_PORT": "4180"}, "http://127.0.0.1:4180"),
        (
            {"UI_PORT": "not-a-port", "VERIFY_BASE_URL": "http://127.0.0.1:4190"},
            "http://127.0.0.1:4190",
        ),
    ],
    ids=["default", "variable", "verify-base-url-wins"],
)
def test_drive_config_base_url_follows_ui_port(env, url):
    result = load_playwright_config(
        ".claude/skills/verify/scripts/drive.config.mjs", **env
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["use"]["baseURL"] == url


def test_drive_config_refuses_bad_ui_port():
    result = load_playwright_config(
        ".claude/skills/verify/scripts/drive.config.mjs", UI_PORT="80"
    )
    assert result.returncode != 0
    assert "UI_PORT must be a whole number" in result.stderr


@pytest.fixture
def foreign_instance():
    """A real launcher in this checkout that verify did not start (#148)."""
    handle = verify.ROOT / "data/ui-testing/instance.json"
    if handle.exists():
        pytest.skip("another UI instance owns this checkout's handle")
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("MUSICDISCOVERY_", "FMA_"))
        and name not in {"DEMO_BUNDLE", "DATABASE_URL", "API_KEY", "OPENAI_API_KEY"}
    }
    launcher = subprocess.Popen(
        [
            sys.executable,
            "scripts/ui_instance.py",
            "start",
            "--port",
            str(free_port()),
        ],
        cwd=verify.ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
    )
    url = None
    for line in launcher.stdout:
        if line.startswith("UI_URL="):
            url = line.strip().removeprefix("UI_URL=")
            break
    assert url, "the foreign launcher did not become ready"
    instance = json.loads(handle.read_text(encoding="utf-8"))["instance"]
    yield url, instance
    if launcher.poll() is None:
        # The authenticated stop removes the handle and bundle on every OS.
        subprocess.run(
            [sys.executable, "scripts/ui_instance.py", "stop"],
            cwd=verify.ROOT,
            env=env,
            capture_output=True,
            timeout=30,
            check=False,
        )
    if launcher.poll() is None:
        launcher.kill()
    launcher.wait(timeout=15)
    launcher.stdout.close()


def health(url):
    with urlopen(url + "__ui_health", timeout=5) as response:
        return json.load(response)


# Needs node on PATH, which every CI job has; without it verify cannot launch.
@pytest.mark.parametrize("same_port", [False, True], ids=["other-port", "same-port"])
def test_verify_leaves_an_instance_it_did_not_start_running(
    foreign_instance, tmp_path, capsys, same_port
):
    url, instance = foreign_instance
    port = int(url.rsplit(":", 1)[1].strip("/")) if same_port else free_port()

    def must_not_drive(run):
        raise AssertionError("verify drove an instance it did not launch")

    argv = ["--port", str(port), "--out", str(tmp_path)]
    assert verify.main(argv, drive=must_not_drive) == 1
    printed = capsys.readouterr().out
    # Verify neither stopped the other instance nor removed its handle or bundle.
    assert health(url) == {"instance": instance}
    handle = verify.ROOT / "data/ui-testing/instance.json"
    assert json.loads(handle.read_text(encoding="utf-8"))["instance"] == instance
    assert (verify.ROOT / "data/ui-testing" / instance).is_dir()
    assert f"| launch | FAIL | another instance ({instance}) owns" in printed
    assert "| cleanup | pass |" in printed
    (evidence,) = tmp_path.iterdir()
    cleanup = (evidence / "cleanup.txt").read_text(encoding="utf-8")
    assert "ui:stop" not in cleanup and "ui:recover" not in cleanup
    assert f"belongs to {instance}" in cleanup


@pytest.mark.parametrize(
    ("saved", "owner"),
    [
        (None, None),
        ({"instance": "run-ffffffffffffffff", "pid": 1, "created": 1.0}, False),
        ({"instance": "run-0123456789abcdef", "pid": 1, "created": 1.0}, True),
        # A launcher that crashed before its readiness line wrote this handle.
        ({"instance": "run-ffffffffffffffff", "pid": "launcher"}, True),
        ("{not json", False),
    ],
    ids=["none", "other-instance", "launched", "crashed-before-ready", "unreadable"],
)
def test_handle_owner_counts_only_this_runs_launcher(tmp_path, saved, owner):
    run = verify.Run(tmp_path, free_port(), None)
    run.handle = tmp_path / "instance.json"
    run.state["instance"] = "run-0123456789abcdef"
    launcher = verify.identity(os.getpid())
    run.state["launcher"].append(launcher)
    if isinstance(saved, dict) and saved["pid"] == "launcher":
        saved = {**saved, **launcher}
    if saved is not None:
        text = saved if isinstance(saved, str) else json.dumps(saved)
        run.handle.write_text(text, encoding="utf-8")
    found = run.handle_owner()
    assert (found if found is None else found[1]) is owner
    handle = by_name(run.leftovers())["handle"]
    assert handle.ok is (owner is not True)


STAND_IN_WRAPPER = """
import json, subprocess, sys, time
from pathlib import Path

import psutil

HANDLE = Path("data/ui-testing/instance.json")
command = sys.argv[1]
if command == "start":
    # Like node's wrapper: the Python launcher runs as a child.
    sys.exit(subprocess.Popen([sys.executable, __file__, "launcher"]).wait())
if command == "launcher":
    # The launcher writes its handle before it prints the readiness line, then
    # crashes or hangs once verify has recorded it (or 5 seconds have passed).
    me = psutil.Process()
    identity = {"pid": me.pid, "created": me.create_time()}
    Path("launcher.json").write_text(json.dumps(identity), encoding="utf-8")
    HANDLE.parent.mkdir(parents=True)
    HANDLE.write_text(json.dumps({"instance": INSTANCE, **identity}), "utf-8")
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            state = json.loads(Path(LAUNCH).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            state = {"launcher": []}
        if identity in state["launcher"]:
            break
        time.sleep(0.05)
    if MODE == "timed-out":
        time.sleep(120)
    sys.exit(3)
if command == "stop":
    sys.exit("stop could not reach the instance")
if command == "recover":
    HANDLE.unlink()
    print("Recovered " + INSTANCE)
"""


class RecordedLauncherClock:
    """verify's clock, jumped past LAUNCH_TIMEOUT once the stand-in is recorded.

    The hung stand-in needs verify to record it and then hit the readiness
    deadline; jumping the clock skips the real-time wait for that deadline.
    The offset stays constant afterwards, so EXIT_TIMEOUT windows still last.
    If verify never records the launcher, the clock never jumps and the test
    waits out the deadline and fails on its assertion, as without the clock.
    """

    sleep = staticmethod(time.sleep)

    def __init__(self, run, checkout):
        self.run = run
        self.identity_file = checkout / "launcher.json"
        self.offset = 0.0

    def monotonic(self):
        if not self.offset and self.identity_file.exists():
            try:
                launcher = json.loads(self.identity_file.read_text("utf-8"))
            except ValueError:  # the stand-in is still writing it
                launcher = None
            if launcher in self.run.state["launcher"]:
                self.offset = verify.LAUNCH_TIMEOUT
        return time.monotonic() + self.offset


@pytest.mark.parametrize("mode", ["crashed", "timed-out"])
def test_launch_owns_a_handle_its_launcher_wrote_before_readiness(
    tmp_path, monkeypatch, mode
):
    """Launch records the wrapper's descendants while it waits for readiness."""
    checkout = tmp_path / "checkout"
    (checkout / "scripts").mkdir(parents=True)
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    instance = "run-0123456789abcdef"
    # verify.py runs `<node> scripts/ui-command.mjs ...` in the checkout; this
    # stand-in for node runs the file as Python.
    (checkout / "scripts/ui-command.mjs").write_text(
        f"MODE = {mode!r}\nINSTANCE = {instance!r}\n"
        f"LAUNCH = {str(evidence / 'launch.json')!r}\n{STAND_IN_WRAPPER}",
        encoding="utf-8",
    )
    monkeypatch.setattr(verify, "ROOT", checkout)
    monkeypatch.setattr(verify, "LAUNCH_TIMEOUT", 10)
    monkeypatch.setattr(verify, "EXIT_TIMEOUT", 1)
    run = verify.Run(evidence, free_port(), None)
    run.node = sys.executable
    if mode == "timed-out":
        monkeypatch.setattr(verify, "time", RecordedLauncherClock(run, checkout))

    def must_not_drive(run):
        raise AssertionError("verify drove an instance that never became ready")

    try:
        assert not run.execute(drive=must_not_drive)
    finally:
        launcher = json.loads((checkout / "launcher.json").read_text("utf-8"))
        if verify.alive(launcher):
            psutil.Process(launcher["pid"]).kill()
    steps = {name: (ok, detail) for name, ok, detail in run.steps}
    failed = "launcher exited with" if mode == "crashed" else "no readiness line"
    assert steps["launch"][0] is False and steps["launch"][1].startswith(failed)
    assert "another instance" not in steps["launch"][1]
    assert steps["cleanup"] == (
        True,
        "no recorded process, listener, handle or instance directory remains",
    )
    # The launcher that wrote the handle was recorded, stopped and recovered.
    assert launcher in run.state["launcher"]
    cleanup = (evidence / "cleanup.txt").read_text(encoding="utf-8")
    assert f"$ npm run ui:recover\nRecovered {instance}" in cleanup
    assert "did not launch" not in cleanup
    assert not run.handle.exists()


# --- SIGTERM (#284) and SIGINT (#299) -------------------------------------------

CHECKOUT_FILES = [
    ".claude/skills/verify/scripts/verify.py",
    ".claude/skills/verify/scripts/doctor.py",
    "scripts/ui-command.mjs",
    "scripts/ui_instance.py",
    "scripts/csp.json",
    "scripts/build_demo_fixture.py",
    "tests/catalog_factory.py",
]


@pytest.fixture
def own_checkout(tmp_path, monkeypatch):
    """A copy of the skill and the launcher, so its handle is never another run's.

    Whatever a run leaves behind is stopped by the PIDs it recorded.
    """
    tree = tmp_path / "checkout"
    for name in CHECKOUT_FILES:
        (tree / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(SCRIPTS.parents[3] / name, tree / name)
    # Without a .venv in the copy, ui-command.mjs runs the `python` on PATH.
    path = os.pathsep.join([str(Path(sys.executable).parent), os.environ["PATH"]])
    monkeypatch.setenv("PATH", path)
    for name in os.environ:
        if name.startswith(("MUSICDISCOVERY_", "FMA_")) or name in {
            "DEMO_BUNDLE",
            "DATABASE_URL",
            "API_KEY",
            "OPENAI_API_KEY",
        }:
            monkeypatch.delenv(name)
    yield tree
    owned = []
    for state in (tmp_path / "out").glob("*/launch.json"):
        owned += json.loads(state.read_text(encoding="utf-8"))["launcher"]
    handle = tree / "data/ui-testing/instance.json"
    if handle.exists():
        saved = json.loads(handle.read_text(encoding="utf-8"))
        owned.append({"pid": saved["pid"], "created": saved["created"]})
    verify.stop_recorded(list(reversed(owned)), [])


def assert_nothing_left(tree, out, port, name="SIGTERM"):
    """No recorded process, listener, handle or run directory, and a FAIL summary."""
    (evidence,) = out.iterdir()
    state = json.loads((evidence / "launch.json").read_text(encoding="utf-8"))
    assert state["launcher"], "the run recorded no launcher"
    assert [o for o in state["launcher"] + state["drive"] if verify.alive(o)] == []
    assert doctor.listening_addresses(port) == []
    assert list((tree / "data/ui-testing").glob("*")) == []  # or never made
    summary = (evidence / "summary.md").read_text(encoding="utf-8")
    assert "Result: **FAIL**" in summary
    assert "| cleanup | pass |" in summary
    assert f"| signal | FAIL | stopped by {name} |" in summary


# Runs verify.py and sends SIGINT to the whole group once the launcher wrote its
# handle, while no poll has recorded that launcher. The run itself gets the signal
# last, so a wrapper that dies of it is already gone when the cleanup starts.
GROUP_SIGINT_RUN = """
import json, os, signal, sys, time

sys.path.insert(0, os.path.dirname(sys.argv[1]))
import verify

HANDLE = verify.ROOT / "data/ui-testing/instance.json"
real_record, sent = verify.Run.record_launcher, []

def record_launcher(self):
    while not sent:
        try:
            writer = json.loads(HANDLE.read_text(encoding="utf-8"))["pid"]
        except (OSError, ValueError):  # not there yet, or half written
            time.sleep(0.01)
            continue
        assert writer not in [o["pid"] for o in self.state["launcher"]]
        sent.append(writer)
        signal.pthread_sigmask(signal.SIG_BLOCK, [signal.SIGINT])
        os.killpg(0, signal.SIGINT)
        verify.wait_gone(self.state["launcher"], 0.5)
        signal.pthread_sigmask(signal.SIG_UNBLOCK, [signal.SIGINT])
    real_record(self)

verify.Run.record_launcher = record_launcher
sys.exit(verify.main(sys.argv[2:]))
"""


@pytest.mark.skipif(
    os.name == "nt", reason="Windows ends a process without letting it catch the signal"
)
@pytest.mark.parametrize(
    "signals", ["one", "repeated", "sigint-to-group", "repeated-sigint-to-group"]
)
def test_sigterm_cleans_up_a_run_that_wrote_its_handle(own_checkout, tmp_path, signals):
    """`repeated` also signals all through the cleanup, which must not abort it.

    Ctrl+C sends SIGINT to the whole process group: the run, node's wrapper, the
    launcher and any command of the cleanup.
    """
    to_group = signals.endswith("sigint-to-group")
    signum = signal.SIGINT if to_group else signal.SIGTERM

    def send():
        if to_group:
            os.killpg(run.pid, signum)
        else:
            run.terminate()

    out, port = tmp_path / "out", free_port()
    handle = own_checkout / "data/ui-testing/instance.json"
    run = subprocess.Popen(
        [
            sys.executable,
            *(["-c", GROUP_SIGINT_RUN] if signals == "sigint-to-group" else []),
            str(own_checkout / ".claude/skills/verify/scripts/verify.py"),
            *("--port", str(port), "--out", str(out)),
        ],
        cwd=own_checkout,
        start_new_session=to_group,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 60
        while not handle.exists():
            assert run.poll() is None, "the run ended before it wrote its handle"
            assert time.monotonic() < deadline, "no handle within 60 seconds"
            time.sleep(0.01)
        if signals != "sigint-to-group":  # that run signals its own group
            send()
        while signals.startswith("repeated") and run.poll() is None:
            assert time.monotonic() < deadline, "the run did not end"
            time.sleep(0.02)
            send()
        code = run.wait(timeout=60)
    finally:
        if run.poll() is None:
            run.kill()
            run.wait()
    assert_nothing_left(own_checkout, out, port, signum.name)
    # One more signal while Python exits, after the cleanup, may end it with -signum.
    assert code == 128 + signum or (signals.startswith("repeated") and code == -signum)
    (evidence,) = out.iterdir()
    cleanup = (evidence / "cleanup.txt").read_text(encoding="utf-8")
    assert "did not launch" not in cleanup


def signal_first(monkeypatch, name, signum=signal.SIGTERM):
    """Make `Run.<name>` get a signal just before it does its work."""
    real = getattr(verify.Run, name)

    def signalled(self, *args):
        signal.raise_signal(signum)
        return real(self, *args)

    monkeypatch.setattr(verify.Run, name, signalled)


# raise_signal reaches the handler on every OS, so these run on Windows too.
@pytest.mark.parametrize(
    "stages",
    [
        ["record_launcher"],
        ["doctor"],
        ["drive"],
        ["cleanup"],
        ["leftovers"],
        ["write_summary"],
        ["doctor", "cleanup", "leftovers", "write_summary"],
    ],
    ids="+".join,
)
def test_sigterm_at_any_stage_leaves_nothing(
    own_checkout, tmp_path, monkeypatch, stages
):
    monkeypatch.setattr(verify, "ROOT", own_checkout)
    for stage in stages:
        signal_first(monkeypatch, stage)
    out, port = tmp_path / "out", free_port()
    before = signal.getsignal(signal.SIGTERM)
    with pytest.raises(SystemExit) as exit_info:
        verify.main(["--port", str(port), "--out", str(out)])
    assert exit_info.value.code == 143
    assert signal.getsignal(signal.SIGTERM) == before
    if stages == ["write_summary"]:
        # Too late for the summary's own rows; the exit code still says it.
        (evidence,) = out.iterdir()
        assert "| cleanup | pass |" in (evidence / "summary.md").read_text("utf-8")
        assert not (own_checkout / "data/ui-testing/instance.json").exists()
        assert doctor.listening_addresses(port) == []
    else:
        assert_nothing_left(own_checkout, out, port)


@pytest.mark.parametrize(
    ("stages", "signums"),
    [
        (["record_launcher"], [signal.SIGINT]),
        (["doctor"], [signal.SIGINT]),
        (["drive"], [signal.SIGINT]),
        (["cleanup"], [signal.SIGINT]),
        (["drive", "cleanup"], [signal.SIGINT, signal.SIGTERM]),
        (["drive", "cleanup"], [signal.SIGTERM, signal.SIGINT]),
    ],
    ids=["launch", "doctor", "drive", "cleanup", "then-sigterm", "after-sigterm"],
)
def test_sigint_fails_the_run_and_names_the_first_signal(
    own_checkout, tmp_path, monkeypatch, stages, signums
):
    monkeypatch.setattr(verify, "ROOT", own_checkout)
    for stage, signum in zip(stages, signums, strict=True):
        signal_first(monkeypatch, stage, signum)
    out, port = tmp_path / "out", free_port()
    before = signal.getsignal(signal.SIGINT)
    try:
        code = verify.main(["--port", str(port), "--out", str(out)])
    except SystemExit as stopped:
        code = stopped.code
    except KeyboardInterrupt:  # would end the whole pytest run
        code = "KeyboardInterrupt"
    assert signal.getsignal(signal.SIGINT) == before
    assert_nothing_left(own_checkout, out, port, signums[0].name)
    assert code == 128 + signums[0]


@pytest.mark.parametrize(
    ("stage", "waits"),
    [("record_launcher", False), ("doctor", True)],
    ids=["before-the-handle", "after-a-stop"],
)
def test_sigterm_cleanup_waits_for_the_launcher_only_after_a_stop(
    own_checkout, tmp_path, monkeypatch, stage, waits
):
    """A needless wait gives whoever sent the SIGTERM time to send SIGKILL."""
    monkeypatch.setattr(verify, "ROOT", own_checkout)
    signal_first(monkeypatch, stage)
    real_wait, timeouts = verify.wait_gone, []

    def wait_gone(owned, timeout):
        timeouts.append(timeout)
        return real_wait(owned, timeout)

    monkeypatch.setattr(verify, "wait_gone", wait_gone)
    with pytest.raises(SystemExit):
        verify.main(["--port", str(free_port()), "--out", str(tmp_path / "out")])
    assert (verify.EXIT_TIMEOUT in timeouts) is waits


@pytest.mark.parametrize("step", ["launch", "drive"])
def test_sigterm_before_a_started_process_is_recorded_still_stops_it(
    own_checkout, tmp_path, monkeypatch, step
):
    """The signal lands between Popen and the record that cleanup works from."""
    monkeypatch.setattr(verify, "ROOT", own_checkout)
    cli = own_checkout / "node_modules/@playwright/test/cli.js"
    cli.parent.mkdir(parents=True)
    cli.write_text("setTimeout(() => {}, 120000);", encoding="utf-8")
    real_identity, real_step, current, pids = verify.identity, verify.Run.step, [], []

    def step_named(self, name, action):
        current.append(name)
        return real_step(self, name, action)

    def signalled_identity(pid):
        if current[-1] == step and not pids:
            pids.append(real_identity(pid))
            signal.raise_signal(signal.SIGTERM)
        return real_identity(pid)

    monkeypatch.setattr(verify.Run, "step", step_named)
    monkeypatch.setattr(verify, "identity", signalled_identity)
    out, port = tmp_path / "out", free_port()
    with pytest.raises(SystemExit) as exit_info:
        verify.main(["--port", str(port), "--out", str(out)])
    assert exit_info.value.code == 143
    assert pids and not verify.alive(pids[0])
    (evidence,) = out.iterdir()
    assert "| cleanup | pass |" in (evidence / "summary.md").read_text("utf-8")
    assert not (own_checkout / "data/ui-testing/instance.json").exists()


def test_sigterm_before_the_handles_writer_is_recorded_still_owns_the_handle(
    own_checkout, tmp_path, monkeypatch
):
    """The launcher wrote its handle, but no poll has seen the launcher yet."""
    monkeypatch.setattr(verify, "ROOT", own_checkout)
    handle = own_checkout / "data/ui-testing/instance.json"
    real_record, writers = verify.Run.record_launcher, []

    def record_launcher(self):
        deadline = time.monotonic() + 60
        while not writers:
            assert time.monotonic() < deadline, "no handle within 60 seconds"
            try:
                writers.append(json.loads(handle.read_text(encoding="utf-8"))["pid"])
            except (OSError, ValueError):  # not there yet, or half written
                time.sleep(0.01)
                continue
            assert writers[0] not in [o["pid"] for o in self.state["launcher"]]
            signal.raise_signal(signal.SIGTERM)
        real_record(self)

    monkeypatch.setattr(verify.Run, "record_launcher", record_launcher)
    out, port = tmp_path / "out", free_port()
    with pytest.raises(SystemExit) as exit_info:
        verify.main(["--port", str(port), "--out", str(out)])
    assert exit_info.value.code == 143
    assert_nothing_left(own_checkout, out, port)
    (evidence,) = out.iterdir()
    state = json.loads((evidence / "launch.json").read_text(encoding="utf-8"))
    assert writers[0] in [o["pid"] for o in state["launcher"]]
    cleanup = (evidence / "cleanup.txt").read_text(encoding="utf-8")
    assert "$ npm run ui:stop" in cleanup and "did not launch" not in cleanup


def test_a_second_sigterm_does_not_interrupt_the_unwinding_of_the_first(
    own_checkout, tmp_path, monkeypatch
):
    """It lands before the cleanup's shield is up, so only the handler can stop it."""
    monkeypatch.setattr(verify, "ROOT", own_checkout)
    unwound = []

    def drive(run):
        try:
            signal.raise_signal(signal.SIGTERM)
        finally:
            assert not run.shielded
            signal.raise_signal(signal.SIGTERM)
            unwound.append(True)

    out, port = tmp_path / "out", free_port()
    with pytest.raises(SystemExit) as exit_info:
        verify.main(["--port", str(port), "--out", str(out)], drive=drive)
    assert exit_info.value.code == 143
    assert unwound, "the second signal cut the unwinding short"
    assert_nothing_left(own_checkout, out, port)


def test_cleanup_survives_a_drive_process_that_ends_while_it_looks(
    tmp_path, monkeypatch
):
    """Ctrl+C reaches the browsers too, so they end while cleanup lists them (#299)."""
    parent = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import subprocess, sys, time\n"
            "for _ in range(2):\n"
            "    subprocess.Popen([sys.executable, '-c', 'import time; "
            "time.sleep(120)'])\n"
            "time.sleep(120)",
        ]
    )
    run = verify.Run(tmp_path, free_port(), None)
    run.handle = tmp_path / "instance.json"
    run.state["drive"].append(verify.identity(parent.pid))
    children, ended = [], []
    real_identity = verify.identity

    def identity(pid):
        if not ended:
            ended.append(pid)
            raise psutil.NoSuchProcess(pid)
        return real_identity(pid)

    try:
        deadline = time.monotonic() + 30
        while len(children) < 2:
            assert time.monotonic() < deadline, "the stand-in started no children"
            time.sleep(0.02)
            children = psutil.Process(parent.pid).children()
        monkeypatch.setattr(verify, "identity", identity)
        run.cleanup()
        (other,) = (child for child in children if child.pid != ended[0])
        assert other.pid in [o["pid"] for o in run.state["drive"]]
        assert parent.wait(timeout=5) is not None
        assert not other.is_running() or other.status() == psutil.STATUS_ZOMBIE
    finally:
        for process in [*children, parent]:
            with contextlib.suppress(psutil.NoSuchProcess):
                process.kill()
        parent.wait()


def test_cleanup_commands_run_outside_the_group_that_ctrl_c_signals(
    tmp_path, monkeypatch
):
    """Windows has no process groups of this kind; there the PID always differs."""
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/ui-command.mjs").write_text(
        "import os\nprint('group', getattr(os, 'getpgrp', os.getpid)())",
        encoding="utf-8",
    )
    monkeypatch.setattr(verify, "ROOT", tmp_path)
    run = verify.Run(tmp_path, free_port(), None)
    run.node = sys.executable
    code, output = run.command("stop", name="stop")
    own_group = getattr(os, "getpgrp", os.getpid)()
    assert code == 0 and "group " in output
    assert f"group {own_group}" not in output.splitlines()
