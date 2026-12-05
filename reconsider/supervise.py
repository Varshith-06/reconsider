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

  queue        `python -m reconsider.supervise queue add --name NAME [--heartbeat F] -- CMD ...`
               Jobs wait in runs/_supervisor/queue/ and start one at a time: the next
               one starts as soon as the current job finishes or gives up (and the
               guardian also starts one whenever nothing is running), so the GPU never
               sits idle waiting for someone to notice.

  notify       Every finish, give-up and restart is appended to runs/_supervisor/events.log
               and shown as a Windows desktop notification.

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





def notify(title: str, body: str) -> None:
    """events.log line plus a desktop notification (best effort, never raises)."""
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    with open(STATE_DIR / "events.log", "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {title}: {body}\n")
    if not IS_WIN or os.environ.get("RECONSIDER_NO_TOAST"):
        return
    esc = lambda t: t.replace("'", "''").replace("&", "and").replace("<", "(").replace(">", ")")  # noqa: E731
    ps = (
        "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] > $null;"
        "$x = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent("
        "[Windows.UI.Notifications.ToastTemplateType]::ToastText02);"
        f"$t = $x.GetElementsByTagName('text'); $t[0].AppendChild($x.CreateTextNode('{esc(title)}')) > $null;"
        f"$t[1].AppendChild($x.CreateTextNode('{esc(body)}')) > $null;"
        "$app = '{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\\WindowsPowerShell\\v1.0\\powershell.exe';"
        "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($app).Show("
        "[Windows.UI.Notifications.ToastNotification]::new($x))"
    )
    try:
        subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps], capture_output=True, timeout=30,
                       creationflags=subprocess.CREATE_NO_WINDOW)
    except Exception:  # noqa: BLE001
        pass


def queue_add(name: str, cmd: list[str], heartbeat: str | None, stall_minutes: float, poll: float,
              max_restarts: int, cwd: Path) -> Path:
    (STATE_DIR / "queue").mkdir(parents=True, exist_ok=True)
    n = len(list((STATE_DIR / "queue").glob("*.json")))
    p = (STATE_DIR / "queue") / f"{time.strftime('%Y%m%d-%H%M%S')}-{n:03d}-{name}.json"
    p.write_text(json.dumps({"name": name, "cmd": cmd, "heartbeat": heartbeat, "stall_minutes": stall_minutes,
                             "poll": poll, "max_restarts": max_restarts, "cwd": str(cwd)}, indent=2))
    return p


def _running_jobs() -> list[str]:
    out = []
    for p in STATE_DIR.glob("*.json"):
        st = json.loads(p.read_text())
        if st.get("status") == "running" and "name" in st:
            out.append(st["name"])
    return out


def _launch_supervisor(name: str, cmd: list[str], heartbeat: str | None, stall_minutes: float, poll: float,
                       max_restarts: int, cwd: Path, python: str | None = None) -> subprocess.Popen:
    args = [python or sys.executable, "-m", "reconsider.supervise", "run", "--name", name, "--poll", str(poll),
            "--stall-minutes", str(stall_minutes), "--max-restarts", str(max_restarts)]
    if heartbeat:
        args += ["--heartbeat", heartbeat]
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    return spawn(args + ["--", *cmd], STATE_DIR / f"{name}.supervisor.log", cwd, detached=True)


def start_next(exclude: str | None = None) -> str | None:
    """Start the oldest queued job if nothing else is running. Returns its name."""
    if not (STATE_DIR / "queue").exists():
        return None
    if [j for j in _running_jobs() if j != exclude]:
        return None
    items = sorted((STATE_DIR / "queue").glob("*.json"))
    if not items:
        return None
    q = items[0]
    job = json.loads(q.read_text())
    # mark it running before the supervisor starts, so a guardian tick in between doesn't start a second job
    write_state(job["name"], name=job["name"], cmd=job["cmd"], cwd=job["cwd"], heartbeat=job.get("heartbeat"),
                status="running", supervisor_pid=None, last_check=time.time(), queued_from=q.name)
    _launch_supervisor(job["name"], job["cmd"], job.get("heartbeat"), job.get("stall_minutes", 30),
                       job.get("poll", 60), job.get("max_restarts", 0), Path(job["cwd"]))
    q.unlink()
    notify("reconsider: job started", f"{job['name']} (from the queue)")
    return job["name"]


# ---------------------------------------------------------------------------
# supervisor
# ---------------------------------------------------------------------------
_guardian_rearmed = 0.0


def _check_guardian(name: str, cwd: Path) -> None:
    """The watchers watch each other: if the scheduled guardian hasn't run for 20 minutes, re-register it."""
    global _guardian_rearmed
    gpath = STATE_DIR / GUARDIAN_FILE
    if not IS_WIN or not gpath.exists() or time.time() - _guardian_rearmed < 3600:
        return
    if time.time() - json.loads(gpath.read_text()).get("time", 0) < 4 * GUARDIAN_INTERVAL:
        return
    _guardian_rearmed = time.time()
    script = ROOT / "scripts" / "install_guardian.ps1"
    log_line(name, "guardian has not run for 20+ min; re-registering its scheduled task")
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(script)],
                           capture_output=True, text=True, timeout=120, creationflags=subprocess.CREATE_NO_WINDOW)
        log_line(name, f"re-register: {(r.stdout or r.stderr).strip()[:200]}")
        notify("reconsider: guardian re-registered", "its scheduled task had stopped running")
    except Exception as e:  # noqa: BLE001
        log_line(name, f"could not re-register the guardian: {e!r}")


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
                if 0 < max_restarts < restarts:
                    write_state(name, status="gave_up")
                    return 1
                time.sleep(backoff)
                backoff = min(backoff * 2, 600)
                continue
        started = time.time()
        last_poll, woke_at = started, started
        write_state(name, child_pid=child_pid, child_started=started, last_check=time.time())
        while True:
            time.sleep(poll)
            if read_state(name).get("supervisor_pid") != os.getpid():
                log_line(name, "another supervisor took over this job; exiting")
                return 0
            now = time.time()
            # after the machine sleeps, our own poll gap is long too; give the guardian a few
            # ticks to run again before deciding it has stopped
            if now - last_poll < 3 * poll:
                if woke_at is None or now - woke_at > 2 * GUARDIAN_INTERVAL:
                    _check_guardian(name, cwd)
            else:
                woke_at = now
            last_poll = now
            write_state(name, last_check=now)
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
            nxt = start_next(exclude=name)
            notify("reconsider: job finished", name + (f"; started {nxt}" if nxt else "; queue empty"))
            return 0
        if rc == -999:
            # adopted child ended; we cannot see its exit code. Re-run the command: a resumable job that
            # already finished exits quickly with code 0.
            log_line(name, "adopted child ended; re-running to confirm completion")
        else:
            restarts += 1
            log_line(name, f"job exited with code {rc}; restart {restarts}/{max_restarts or 'unlimited'} in {backoff:.0f}s")
            notify("reconsider: job crashed, restarting", f"{name}: exit {rc}, restart #{restarts}")
        write_state(name, restarts=restarts, last_exit=rc, child_pid=None)
        if 0 < max_restarts < restarts:
            log_line(name, "too many restarts; giving up")
            write_state(name, status="gave_up")
            nxt = start_next(exclude=name)
            notify("reconsider: job GAVE UP", name + (f"; started {nxt}" if nxt else ""))
            return 1
        time.sleep(backoff if rc != -999 else 1)
        backoff = min(backoff * 2, 600)


# ---------------------------------------------------------------------------
# guardian (watches the supervisors)
# ---------------------------------------------------------------------------
GUARDIAN_FILE = "guardian_heartbeat.json"
GUARDIAN_INTERVAL = 300  # Task Scheduler runs the guardian every 5 minutes


def guardian() -> int:
    if not STATE_DIR.exists():
        return 0
    gpath = STATE_DIR / GUARDIAN_FILE
    now = time.time()
    last_run = json.loads(gpath.read_text()).get("time", 0) if gpath.exists() else 0
    # a long gap since the last guardian run means the machine slept or was off: supervisors'
    # timestamps are old for that reason, not because they hung, so don't judge them this tick
    just_woke = now - last_run > 3 * GUARDIAN_INTERVAL
    gpath.write_text(json.dumps({"time": now, "pid": os.getpid()}))
    relaunched = 0
    for p in STATE_DIR.glob("*.json"):
        if p.name == GUARDIAN_FILE:
            continue
        st = json.loads(p.read_text())
        if st.get("status") != "running":
            continue
        name = st["name"]
        if pid_alive(st.get("supervisor_pid")):
            stale_after = max(900, 10 * float(st.get("poll", 60)))
            if just_woke or now - st.get("last_check", now) < stale_after:
                continue
            # alive but not polling: hung. Kill only the supervisor (not /T): the job keeps running
            # and the new supervisor adopts it.
            log_line(name, f"guardian: supervisor pid {st['supervisor_pid']} alive but silent for "
                           f"{(now - st['last_check']) / 60:.0f} min; replacing it")
            if IS_WIN:
                subprocess.run(["taskkill", "/PID", str(st["supervisor_pid"]), "/F"], capture_output=True)
            else:
                try:
                    os.kill(int(st["supervisor_pid"]), signal.SIGKILL)
                except ProcessLookupError:
                    pass
            notify("reconsider: watcher hung, replaced", name)
        else:
            log_line(name, "guardian: supervisor not running; relaunching it")
            notify("reconsider: watcher died, relaunched", name)
        # a job just started from the queue gets a minute for its supervisor to write its pid
        if st.get("supervisor_pid") is None and time.time() - st.get("last_check", 0) < 120:
            continue
        _launch_supervisor(name, st["cmd"], st.get("heartbeat"), st.get("stall_minutes", 30), st.get("poll", 60),
                           st.get("max_restarts", 0), Path(st.get("cwd", ROOT)), st.get("python"))
        relaunched += 1
    start_next()
    return relaunched


def stop(name: str) -> bool:
    """Stop a job for good: mark it stopped (so the guardian leaves it alone), then kill the
    supervisor before the job (so nothing restarts it). The job stays resumable."""
    st = read_state(name)
    if not st:
        return False
    write_state(name, status="stopped", stopped=time.time())
    for pid in (st.get("supervisor_pid"), st.get("child_pid")):
        if pid and pid_alive(pid):
            if IS_WIN:
                subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
            else:
                try:
                    os.killpg(int(pid), signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    os.kill(int(pid), signal.SIGKILL)
    log_line(name, "stopped by request")
    notify("reconsider: job stopped", name)
    return True


def status() -> None:
    if not STATE_DIR.exists():
        print("no supervised jobs")
        return
    gp = STATE_DIR / GUARDIAN_FILE
    if gp.exists():
        print(f"{'(guardian)':30s} last ran {(time.time() - json.loads(gp.read_text())['time']) / 60:.0f} min ago")
    for p in sorted(STATE_DIR.glob("*.json")):
        if p.name == GUARDIAN_FILE:
            continue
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
    if (STATE_DIR / "queue").exists():
        for q in sorted((STATE_DIR / "queue").glob("*.json")):
            print(f"{json.loads(q.read_text())['name']:30s} queued")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m reconsider.supervise")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run a command under the supervisor")
    r.add_argument("--name", required=True)
    r.add_argument("--heartbeat", help="file the job rewrites as it progresses (stall detection)")
    r.add_argument("--stall-minutes", type=float, default=30)
    r.add_argument("--poll", type=float, default=60)
    r.add_argument("--max-restarts", type=int, default=0, help="0 = never give up")
    r.add_argument("--backoff", type=float, default=30, help="seconds before the first restart (doubles, max 600)")
    r.add_argument("--detach", action="store_true", help="start the supervisor in the background and return")
    r.add_argument("command", nargs=argparse.REMAINDER)
    q = sub.add_parser("queue", help="queue a job to start when nothing else is running")
    q.add_argument("--name", required=True)
    q.add_argument("--heartbeat")
    q.add_argument("--stall-minutes", type=float, default=30)
    q.add_argument("--poll", type=float, default=60)
    q.add_argument("--max-restarts", type=int, default=0, help="0 = never give up")
    q.add_argument("command", nargs=argparse.REMAINDER)
    sp = sub.add_parser("stop", help="stop a job and keep it from being restarted (resume later with run/queue)")
    sp.add_argument("name")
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
    if a.cmd == "stop":
        ok = stop(a.name)
        print(f"stopped {a.name}" if ok else f"no job named {a.name}")
        return 0 if ok else 1
    if a.cmd == "queue":
        cmd = a.command[1:] if a.command and a.command[0] == "--" else a.command
        if not cmd:
            ap.error("give the command after --")
        p = queue_add(a.name, cmd, a.heartbeat, a.stall_minutes, a.poll, a.max_restarts, Path.cwd())
        print(f"queued {p.name}")
        started = start_next()
        if started:
            print(f"nothing was running: started {started}")
        return 0
    cmd = a.command[1:] if a.command and a.command[0] == "--" else a.command
    if not cmd:
        ap.error("give the command after --")
    if a.detach:
        p = _launch_supervisor(a.name, cmd, a.heartbeat, a.stall_minutes, a.poll, a.max_restarts, Path.cwd())
        print(f"supervisor started (pid {p.pid}); state: {state_path(a.name)}")
        return 0
    return supervise(a.name, cmd, a.heartbeat, a.stall_minutes, a.poll, a.max_restarts, Path.cwd(), a.backoff)


if __name__ == "__main__":
    sys.exit(main())
