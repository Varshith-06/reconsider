"""The supervisor restarts a crashing job and stops once it succeeds."""
import json
import os
import time
import sys

from reconsider import supervise as sup


def test_restarts_until_success(tmp_path, monkeypatch):
    monkeypatch.setattr(sup, "STATE_DIR", tmp_path / "_sup")
    counter = tmp_path / "count.txt"
    # fails twice, then succeeds
    script = (
        "import pathlib,sys\n"
        f"p=pathlib.Path(r'{counter}')\n"
        "n=int(p.read_text()) if p.exists() else 0\n"
        "p.write_text(str(n+1))\n"
        "sys.exit(0 if n>=2 else 3)\n"
    )
    rc = sup.supervise("flaky", [sys.executable, "-c", script], None, 0, poll=0.2, max_restarts=5,
                       cwd=tmp_path, backoff=0.1)
    assert rc == 0
    assert counter.read_text() == "3"
    st = json.loads((tmp_path / "_sup" / "flaky.json").read_text())
    assert st["status"] == "finished" and st["restarts"] == 2


def test_gives_up(tmp_path, monkeypatch):
    monkeypatch.setattr(sup, "STATE_DIR", tmp_path / "_sup")
    rc = sup.supervise("bad", [sys.executable, "-c", "import sys; sys.exit(1)"], None, 0, poll=0.2,
                       max_restarts=1, cwd=tmp_path, backoff=0.1)
    assert rc == 1
    assert json.loads((tmp_path / "_sup" / "bad.json").read_text())["status"] == "gave_up"


def test_stall_detection_kills_and_restarts(tmp_path, monkeypatch):
    monkeypatch.setattr(sup, "STATE_DIR", tmp_path / "_sup")
    marker = tmp_path / "ran.txt"
    hb = tmp_path / "hb.json"
    # first run hangs without touching the heartbeat; second run succeeds
    script = (
        "import pathlib,sys,time\n"
        f"m=pathlib.Path(r'{marker}')\n"
        "if not m.exists():\n    m.write_text('1'); time.sleep(600)\n"
        "sys.exit(0)\n"
    )
    rc = sup.supervise("hang", [sys.executable, "-c", script], str(hb), stall_minutes=0.03, poll=0.3,
                       max_restarts=3, cwd=tmp_path, backoff=0.1)
    assert rc == 0
    st = json.loads((tmp_path / "_sup" / "hang.json").read_text())
    assert st["restarts"] == 1


def test_guardian_relaunches_dead_supervisor(tmp_path, monkeypatch):
    monkeypatch.setattr(sup, "STATE_DIR", tmp_path / "_sup")
    launched = []
    monkeypatch.setattr(sup, "spawn", lambda cmd, log, cwd, detached=False: launched.append(cmd))
    sup.write_state("job", name="job", cmd=["python", "-c", "pass"], cwd=str(tmp_path), status="running",
                    supervisor_pid=999999, poll=60, last_check=0)
    sup.write_state("done", name="done", cmd=["x"], status="finished", supervisor_pid=999999)
    assert sup.guardian() == 1
    assert launched and launched[0][-3:] == ["python", "-c", "pass"]


def test_queue_starts_next_job_only_when_idle(tmp_path, monkeypatch):
    monkeypatch.setattr(sup, "STATE_DIR", tmp_path / "_sup")
    launched = []
    monkeypatch.setattr(sup, "spawn", lambda cmd, log, cwd, detached=False: launched.append(cmd))
    sup.write_state("busy", name="busy", cmd=["x"], status="running", supervisor_pid=os.getpid(), last_check=time.time())
    sup.queue_add("next1", ["echo", "1"], None, 30, 60, 5, tmp_path)
    sup.queue_add("next2", ["echo", "2"], None, 30, 60, 5, tmp_path)
    assert sup.start_next() is None and not launched  # something is running
    sup.write_state("busy", status="finished")
    assert sup.start_next() == "next1"
    assert sup.read_state("next1")["status"] == "running"
    assert len(list((tmp_path / "_sup" / "queue").glob("*.json"))) == 1
    assert sup.start_next() is None  # next1 now counts as running
    assert (tmp_path / "_sup" / "events.log").exists()


def test_guardian_replaces_hung_supervisor_but_not_after_sleep(tmp_path, monkeypatch):
    monkeypatch.setattr(sup, "STATE_DIR", tmp_path / "_sup")
    launched, killed = [], []
    monkeypatch.setattr(sup, "spawn", lambda cmd, log, cwd, detached=False: launched.append(cmd))
    monkeypatch.setattr(sup.subprocess, "run", lambda args, **kw: killed.append(args))
    # alive supervisor (this test process) whose last poll was 1 hour ago
    sup.write_state("job", name="job", cmd=["x"], status="running", supervisor_pid=os.getpid(), poll=60,
                    last_check=time.time() - 3600, cwd=str(tmp_path))
    sup.guardian()  # first run ever: treated as just woken, so no judgement
    assert not killed and not launched
    sup.guardian()  # guardian ran moments ago, so the old timestamp means a hang
    assert killed and launched
