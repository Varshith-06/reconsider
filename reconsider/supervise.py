"""Watchdog for long runs: restart on crash or hang, and restart the watchdog too.

Two layers:

  supervisor   `python -m reconsider.supervise run --name NAME [--heartbeat FILE] -- CMD ...`
               Starts CMD, polls it, restarts it (with backoff) when it exits
               non-zero or when its heartbeat file goes stale (a hang). Exits once
               CMD succeeds. Its own state, including a timestamp refreshed every
               poll, lives in runs/_supervisor/NAME.json; output goes to NAME.log.

  guardian     `python -m reconsider.supervise guardian`
               Short-lived: checks every supervisor state file and relaunches any
               supervisor whose process is gone or whose timestamp is stale (killed
               by low memory, a reboot, a closed terminal ...), unless its job
               already finished. Schedule it every few minutes:
                 Windows: scripts/install_guardian.ps1 (Task Scheduler)
                 Linux:   cron, or `while true; do python -m reconsider.supervise guardian; sleep 300; done`

The jobs themselves must be resumable (the pipeline is), so a restart continues
instead of starting over.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATE_DIR = ROOT / "runs" / "_supervisor"
IS_WIN = os.name == "nt"


# ---------------------------------------------------------------------------
# process helpers (no psutil dependency)
# ---------------------------------------------------------------------------
def pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    if IS_WIN:
        import ctypes

        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
        k32.CloseHandle(h)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def kill_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if IS_WIN:
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
    else:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            time.sleep(10)
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        pass


def spawn(cmd: list[str], log_path: Path, cwd: Path, detached: bool = False) -> subprocess.Popen:
    cmd = list(cmd)
    # Windows does not resolve a relative program path against `cwd`; do it here
    if ("/" in cmd[0] or "\\" in cmd[0]) and not Path(cmd[0]).is_absolute():
        cmd[0] = str((Path(cwd) / cmd[0]).resolve())
    log = open(log_path, "ab", buffering=0)
    kw: dict = {"cwd": str(cwd), "stdout": log, "stderr": subprocess.STDOUT, "stdin": subprocess.DEVNULL}
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    if IS_WIN:
        flags = subprocess.CREATE_NEW_PROCESS_GROUP
        if detached:
            flags |= subprocess.DETACHED_PROCESS | subprocess.CREATE_NO_WINDOW
        kw["creationflags"] = flags
    else:
        kw["start_new_session"] = True
    return subprocess.Popen(cmd, env=env, **kw)


# ---------------------------------------------------------------------------
# state
# ---------------------------------------------------------------------------
def state_path(name: str) -> Path:
    return STATE_DIR / f"{name}.json"


def read_state(name: str) -> dict:
    p = state_path(name)
    return json.loads(p.read_text()) if p.exists() else {}


def write_state(job: str, **upd) -> dict:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    st = read_state(job)
    st.update(upd)
    tmp = state_path(job).with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=2))
    tmp.replace(state_path(job))
    return st


def log_line(name: str, msg: str) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    with open(STATE_DIR / f"{name}.log", "a", encoding="utf-8") as f:
        f.write(f"[supervisor {time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")


# ---------------------------------------------------------------------------
# supervisor
# ---------------------------------------------------------------------------
def supervise(name: str, cmd: list[str], heartbeat: str | None, stall_minutes: float, poll: float,
              max_restarts: int, cwd: Path, backoff: float = 30.0) -> int:
    st = read_state(name)
    if st.get("status") == "finished" and st.get("cmd") == cmd:
        log_line(name, "job already finished; nothing to do")
        return 0
    restarts = st.get("restarts", 0) if st.get("cmd") == cmd else 0
    write_state(name, name=name, cmd=cmd, cwd=str(cwd), heartbeat=heartbeat, stall_minutes=stall_minutes,
                poll=poll, max_restarts=max_restarts, supervisor_pid=os.getpid(), status="running",
                restarts=restarts, last_check=time.time(), python=sys.executable)
    log_path = STATE_DIR / f"{name}.log"
    hb = Path(heartbeat) if heartbeat else None
    if hb and not hb.is_absolute():
        hb = cwd / hb

    # adopt a child left running by a previous supervisor (it was killed, the job was not)
    old_child = st.get("child_pid")
    while True:
        if old_child and pid_alive(old_child) and st.get("cmd") == cmd:
            log_line(name, f"adopting running child pid {old_child}")
            child = None
            child_pid = old_child
            old_child = None
        else:
            log_line(name, f"starting (restart #{restarts}): {' '.join(cmd)}")
            try:
                child = spawn(cmd, log_path, cwd)
                child_pid = child.pid
            except OSError as e:  # could not even start: count it as a failed attempt
                log_line(name, f"could not start the job: {e!r}")
                restarts += 1
                write_state(name, restarts=restarts, last_exit="spawn_failed", child_pid=None)
                if restarts > max_restarts:
                    write_state(name, status="gave_up")
                    return 1
                time.sleep(backoff)
                backoff = min(backoff * 2, 600)
                continue
        started = time.time()
        write_state(name, child_pid=child_pid, child_started=started, last_check=time.time())
        while True:
            time.sleep(poll)
            if read_state(name).get("supervisor_pid") != os.getpid():
                log_line(name, "another supervisor took over this job; exiting")
                return 0
            write_state(name, last_check=time.time())
            if child is not None:
                rc = child.poll()
            else:
                rc = None if pid_alive(child_pid) else -999  # adopted: exit code unknown
            if rc is not None:
                break
            if hb and stall_minutes > 0:
                ref = hb.stat().st_mtime if hb.exists() else started
                ref = max(ref, started)
                if time.time() - ref > stall_minutes * 60:
                    log_line(name, f"heartbeat stale for {stall_minutes} min: killing pid {child_pid}")
                    if child is not None:
                        kill_tree(child)
                    else:
                        subprocess.run(["taskkill", "/PID", str(child_pid), "/T", "/F"], capture_output=True) if IS_WIN \
                            else os.kill(child_pid, signal.SIGKILL)
                    rc = -998
                    break
        if rc == 0:
            log_line(name, "job finished successfully")
            write_state(name, status="finished", child_pid=None, finished=time.time())
            return 0
        if rc == -999:
            # adopted child ended; we cannot see its exit code. Re-run the command: a resumable job that
            # already finished exits quickly with code 0.
            log_line(name, "adopted child ended; re-running to confirm completion")
        else:
            restarts += 1
            log_line(name, f"job exited with code {rc}; restart {restarts}/{max_restarts} in {backoff:.0f}s")
        write_state(name, restarts=restarts, last_exit=rc, child_pid=None)
        if restarts > max_restarts:
            log_line(name, "too many restarts; giving up")
            write_state(name, status="gave_up")
            return 1
        time.sleep(backoff if rc != -999 else 1)
        backoff = min(backoff * 2, 600)


# ---------------------------------------------------------------------------
# guardian (watches the supervisors)
# ---------------------------------------------------------------------------
def guardian() -> int:
    if not STATE_DIR.exists():
        return 0
    relaunched = 0
    for p in STATE_DIR.glob("*.json"):
        st = json.loads(p.read_text())
        if st.get("status") != "running":
            continue
        # an alive supervisor is left alone even if its timestamp is old (e.g. the laptop slept);
        # only a dead one is replaced, so two supervisors never run the same job
        if pid_alive(st.get("supervisor_pid")):
            continue
        name = st["name"]
        log_line(name, "guardian: supervisor not running; relaunching it")
        py = st.get("python") or sys.executable
        cmd = [py, "-m", "reconsider.supervise", "run", "--name", name, "--poll", str(st.get("poll", 60)),
               "--stall-minutes", str(st.get("stall_minutes", 30)), "--max-restarts", str(st.get("max_restarts", 20))]
        if st.get("heartbeat"):
            cmd += ["--heartbeat", st["heartbeat"]]
        cmd += ["--", *st["cmd"]]
        spawn(cmd, STATE_DIR / f"{name}.supervisor.log", Path(st.get("cwd", ROOT)), detached=True)
        relaunched += 1
    return relaunched


def status() -> None:
    if not STATE_DIR.exists():
        print("no supervised jobs")
        return
    for p in sorted(STATE_DIR.glob("*.json")):
        st = json.loads(p.read_text())
        age = time.time() - st.get("last_check", 0)
        hb = st.get("heartbeat")
        hb_info = ""
        if hb:
            hbp = Path(st.get("cwd", ROOT)) / hb if not Path(hb).is_absolute() else Path(hb)
            if hbp.exists():
                try:
                    h = json.loads(hbp.read_text())
                    hb_info = f"  stage={h.get('stage')} {h.get('done')}/{h.get('total')} at {h.get('time_str')}"
                except Exception:
                    pass
        print(f"{st['name']:30s} {st.get('status'):9s} restarts={st.get('restarts', 0):<3d} "
              f"supervisor_alive={pid_alive(st.get('supervisor_pid'))} child_alive={pid_alive(st.get('child_pid'))} "
              f"checked {age:.0f}s ago{hb_info}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m reconsider.supervise")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run a command under the supervisor")
    r.add_argument("--name", required=True)
    r.add_argument("--heartbeat", help="file the job rewrites as it progresses (stall detection)")
    r.add_argument("--stall-minutes", type=float, default=30)
    r.add_argument("--poll", type=float, default=60)
    r.add_argument("--max-restarts", type=int, default=20)
    r.add_argument("--backoff", type=float, default=30, help="seconds before the first restart (doubles, max 600)")
    r.add_argument("--detach", action="store_true", help="start the supervisor in the background and return")
    r.add_argument("command", nargs=argparse.REMAINDER)
    sub.add_parser("guardian", help="relaunch dead supervisors (run every few minutes)")
    sub.add_parser("status", help="show supervised jobs")
    a = ap.parse_args(argv)
    if a.cmd == "guardian":
        n = guardian()
        if n:
            print(f"relaunched {n} supervisor(s)")
        return 0
    if a.cmd == "status":
        status()
        return 0
    cmd = a.command[1:] if a.command and a.command[0] == "--" else a.command
    if not cmd:
        ap.error("give the command after --")
    if a.detach:
        args = [sys.executable, "-m", "reconsider.supervise", "run", "--name", a.name, "--poll", str(a.poll),
                "--stall-minutes", str(a.stall_minutes), "--max-restarts", str(a.max_restarts),
                "--backoff", str(a.backoff)]
        if a.heartbeat:
            args += ["--heartbeat", a.heartbeat]
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        p = spawn(args + ["--", *cmd], STATE_DIR / f"{a.name}.supervisor.log", Path.cwd(), detached=True)
        print(f"supervisor started (pid {p.pid}); state: {state_path(a.name)}")
        return 0
    return supervise(a.name, cmd, a.heartbeat, a.stall_minutes, a.poll, a.max_restarts, Path.cwd(), a.backoff)


if __name__ == "__main__":
    sys.exit(main())
