#!/usr/bin/env python3
"""Detached launcher and status entry for supplementary experiment runs.

The launcher never clears result directories. It starts the serial run_all.py
orchestrator with its requested phase/backend/device, and records the exact
resume-relevant argv for inspection. The orchestrator remains responsible for
skipping already verified cells.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SUPPLEMENT_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_ROOT = SUPPLEMENT_ROOT / "runtime" / "launcher"
LOG_ROOT = SUPPLEMENT_ROOT / "logs" / "detached"
FORMAL_STATE = RUNTIME_ROOT / "run_all_state.json"
FORMAL_LOCK = RUNTIME_ROOT / "run_all.lock"
FORMAL_REQUEST_LOCK = RUNTIME_ROOT / "run_all_request.lock"
SMOKE_STATE = RUNTIME_ROOT / "detached_smoke_state.json"
SMOKE_LOCK = RUNTIME_ROOT / "detached_smoke.lock"
SMOKE_REQUEST_LOCK = RUNTIME_ROOT / "detached_smoke_request.lock"
ORCHESTRATOR = SUPPLEMENT_ROOT / "quantization" / "run_all.py"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    encoded = json.dumps(value, indent=2, sort_keys=True) + "\n"
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    directory_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def process_snapshot(pid: int) -> dict[str, Any] | None:
    proc = Path("/proc") / str(pid)
    try:
        cmdline = (proc / "cmdline").read_bytes()
        stat = (proc / "stat").read_text(encoding="utf-8")
    except (FileNotFoundError, ProcessLookupError, PermissionError, OSError):
        return None
    close_paren = stat.rfind(")")
    if close_paren < 0:
        return None
    fields_after_comm = stat[close_paren + 1 :].split()
    if len(fields_after_comm) <= 19:
        return None
    return {
        "start_ticks": fields_after_comm[19],
        "cmdline_sha256": sha256_bytes(cmdline),
        "cmdline": cmdline.replace(b"\0", b" ").decode("utf-8", errors="replace").strip(),
    }


def process_matches(state: dict[str, Any], prefix: str = "controller") -> bool:
    pid = state.get(f"{prefix}_pid")
    if not isinstance(pid, int) or pid <= 0:
        return False
    snapshot = process_snapshot(pid)
    if snapshot is None:
        return False
    return (
        snapshot["start_ticks"] == state.get(f"{prefix}_start_ticks")
        and snapshot["cmdline_sha256"] == state.get(f"{prefix}_cmdline_sha256")
    )


def load_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    if not isinstance(value, dict):
        raise RuntimeError(f"invalid launcher state JSON: {path}")
    return value


def describe_status(state_path: Path) -> dict[str, Any]:
    state = load_json(state_path)
    if state is None:
        return {"status": "NOT_STARTED", "state_file": str(state_path)}
    result = dict(state)
    result["controller_alive"] = process_matches(state)
    if state.get("status") in {"STARTING", "RUNNING"} and not result["controller_alive"]:
        result["observed_status"] = "STALE_CONTROLLER_STATE"
    else:
        result["observed_status"] = state.get("status")
    child_pid = state.get("child_pid")
    if isinstance(child_pid, int):
        child = process_snapshot(child_pid)
        result["child_alive"] = bool(
            child
            and child["start_ticks"] == state.get("child_start_ticks")
            and child["cmdline_sha256"] == state.get("child_cmdline_sha256")
        )
    return result


def is_lock_held(path: Path) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        return False


def make_environment(run_root: Path) -> dict[str, str]:
    temp_root = run_root / "tmp"
    cuda_cache = run_root / "cuda-cache"
    xdg_cache = run_root / "xdg-cache"
    for directory in (temp_root, cuda_cache, xdg_cache):
        directory.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.update(
        {
            "TMPDIR": str(temp_root),
            "TMP": str(temp_root),
            "TEMP": str(temp_root),
            "CUDA_CACHE_PATH": str(cuda_cache),
            "XDG_CACHE_HOME": str(xdg_cache),
            "GATZK_SUPPLEMENTARY_ROOT": str(SUPPLEMENT_ROOT),
        }
    )
    return environment


def controller_main(request_path: Path) -> int:
    request = load_json(request_path)
    if request is None:
        raise RuntimeError(f"launcher request is missing: {request_path}")
    state_path = Path(request["state_path"])
    run_lock_path = Path(request["run_lock_path"])
    log_path = Path(request["log_path"])
    run_root = Path(request["run_root"])
    command = request["command"]
    if not isinstance(command, list) or not command or not all(isinstance(item, str) for item in command):
        raise RuntimeError("launcher request command must be a non-empty argv array")

    run_lock_path.parent.mkdir(parents=True, exist_ok=True)
    with run_lock_path.open("a+") as run_lock:
        try:
            fcntl.flock(run_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("another supplementary run controller holds the run lock") from error

        log_path.parent.mkdir(parents=True, exist_ok=True)
        controller = process_snapshot(os.getpid())
        if controller is None:
            raise RuntimeError("could not read controller process identity from /proc")
        state: dict[str, Any] = {
            "format": "zkgat_supplementary_detached_run_v1",
            "classification": request["classification"],
            "status": "STARTING",
            "run_id": request["run_id"],
            "controller_pid": os.getpid(),
            "controller_start_ticks": controller["start_ticks"],
            "controller_cmdline_sha256": controller["cmdline_sha256"],
            "controller_cmdline": controller["cmdline"],
            "command": command,
            "command_display": shlex.join(command),
            "resume_parameters": request.get("resume_parameters", {}),
            "request_path": str(request_path),
            "run_lock_path": str(run_lock_path),
            "state_path": str(state_path),
            "log_path": str(log_path),
            "run_root": str(run_root),
            "started_at_utc": utc_now(),
        }
        atomic_json(state_path, state)
        env = make_environment(run_root)
        try:
            with log_path.open("a", encoding="utf-8", buffering=1) as log:
                log.write(f"[{utc_now()}] CONTROLLER_START run_id={request['run_id']} pid={os.getpid()}\n")
                log.write(f"COMMAND {json.dumps(command)}\n")
                log.write(f"WORKING_DIRECTORY {SUPPLEMENT_ROOT}\n")
                for key in ("TMPDIR", "CUDA_CACHE_PATH", "XDG_CACHE_HOME"):
                    log.write(f"ENV_{key} {env[key]}\n")
                child = subprocess.Popen(
                    command,
                    cwd=SUPPLEMENT_ROOT,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    close_fds=True,
                )
                child_identity = process_snapshot(child.pid)
                state.update(
                    {
                        "status": "RUNNING",
                        "child_pid": child.pid,
                        "child_start_ticks": child_identity["start_ticks"] if child_identity else None,
                        "child_cmdline_sha256": child_identity["cmdline_sha256"] if child_identity else None,
                        "child_cmdline": child_identity["cmdline"] if child_identity else None,
                    }
                )
                atomic_json(state_path, state)
                child_return_code = child.wait()
                state.update(
                    {
                        "status": "SUCCEEDED" if child_return_code == 0 else "FAILED",
                        "child_return_code": child_return_code,
                        "finished_at_utc": utc_now(),
                    }
                )
                log.write(f"[{utc_now()}] CONTROLLER_FINISH exit_code={child_return_code}\n")
                atomic_json(state_path, state)
                return child_return_code
        except Exception as error:
            state.update({"status": "FAILED", "error": str(error), "finished_at_utc": utc_now()})
            atomic_json(state_path, state)
            with log_path.open("a", encoding="utf-8") as log:
                log.write(f"[{utc_now()}] CONTROLLER_ERROR {error}\n")
            return 1


def launch_controller(command: list[str], classification: str,
                      state_path: Path, run_lock_path: Path, request_lock_path: Path,
                      run_id: str, resume_parameters: dict[str, Any]) -> dict[str, Any]:
    if not command:
        raise RuntimeError("no orchestrator command was constructed")
    state_path.parent.mkdir(parents=True, exist_ok=True)
    request_root = RUNTIME_ROOT / "requests"
    run_root = RUNTIME_ROOT / run_id
    log_path = LOG_ROOT / f"{run_id}.log"
    for path in (request_root, run_root, log_path.parent):
        path.mkdir(parents=True, exist_ok=True)
    request_path = request_root / f"{run_id}.json"
    request = {
        "run_id": run_id,
        "classification": classification,
        "command": command,
        "resume_parameters": resume_parameters,
        "state_path": str(state_path),
        "run_lock_path": str(run_lock_path),
        "log_path": str(log_path),
        "run_root": str(run_root),
    }
    atomic_json(request_path, request)

    request_lock_path.parent.mkdir(parents=True, exist_ok=True)
    with request_lock_path.open("a+") as request_lock:
        try:
            fcntl.flock(request_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("another launcher request is being started") from error
        if is_lock_held(run_lock_path):
            prior = describe_status(state_path)
            raise RuntimeError(
                f"a supplementary controller already holds the run lock (pid={prior.get('controller_pid')}, "
                f"status={prior.get('observed_status')})"
            )
        prior = load_json(state_path)
        if prior and prior.get("status") in {"STARTING", "RUNNING"} and process_matches(prior):
            raise RuntimeError(
                f"a supplementary controller is still active (pid={prior.get('controller_pid')}, "
                f"run_id={prior.get('run_id')})"
            )
        atomic_json(
            state_path,
            {
                "format": "zkgat_supplementary_detached_run_v1",
                "classification": classification,
                "status": "START_REQUESTED",
                "run_id": run_id,
                "command": command,
                "command_display": shlex.join(command),
                "resume_parameters": resume_parameters,
                "request_path": str(request_path),
                "state_path": str(state_path),
                "log_path": str(log_path),
                "run_root": str(run_root),
                "requested_at_utc": utc_now(),
            },
        )
        env = make_environment(run_root)
        log_stream = log_path.open("ab", buffering=0)
        try:
            subprocess.Popen(
                [sys.executable, "-u", str(Path(__file__).resolve()), "__controller", "--request", str(request_path)],
                cwd=SUPPLEMENT_ROOT,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log_stream,
                stderr=subprocess.STDOUT,
                close_fds=True,
                start_new_session=True,
            )
        finally:
            log_stream.close()

        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            current = load_json(state_path) or {}
            if current.get("run_id") == run_id and current.get("status") in {"RUNNING", "SUCCEEDED", "FAILED"}:
                return current
            time.sleep(0.05)
        raise RuntimeError(f"detached controller did not acknowledge startup; inspect {log_path}")


def start_formal(args: argparse.Namespace) -> int:
    if not ORCHESTRATOR.is_file():
        raise RuntimeError(f"serial orchestrator is not present yet: {ORCHESTRATOR}")
    command = [
        sys.executable,
        "-u",
        str(ORCHESTRATOR),
        "--phase",
        args.phase,
        "--backend",
        args.backend,
        "--device",
        str(args.device),
    ]
    run_id = "run_all_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    resume_parameters = {
        "phase": args.phase,
        "backend": args.backend,
        "device": args.device,
        "resume_policy": "orchestrator-owned; launcher never clears results",
    }
    state = launch_controller(
        command,
        "FORMAL_SERIAL_RUN",
        FORMAL_STATE,
        FORMAL_LOCK,
        FORMAL_REQUEST_LOCK,
        run_id,
        resume_parameters,
    )
    print(
        f"DETACHED_RUN_STARTED run_id={run_id} controller_pid={state.get('controller_pid')} "
        f"phase={args.phase} backend={args.backend} device={args.device} log={state.get('log_path')}"
    )
    return 0


def start_smoke(args: argparse.Namespace) -> int:
    run_id = "detached_smoke_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    marker_path = SUPPLEMENT_ROOT / "tests" / "detached_smoke" / run_id / "marker.json"
    smoke_script = SUPPLEMENT_ROOT / "tests" / "detached_marker_job.py"
    command = [sys.executable, "-u", str(smoke_script), "--marker", str(marker_path), "--delay", str(args.delay)]
    state = launch_controller(
        command,
        "NONFORMAL_DETACHMENT_SMOKE_ONLY",
        SMOKE_STATE,
        SMOKE_LOCK,
        SMOKE_REQUEST_LOCK,
        run_id,
        {"smoke_only": True, "marker_path": str(marker_path), "delay_seconds": args.delay},
    )
    print(
        f"DETACHED_SMOKE_STARTED run_id={run_id} controller_pid={state.get('controller_pid')} "
        f"marker={marker_path} log={state.get('log_path')}"
    )
    return 0


def show_status(args: argparse.Namespace) -> int:
    state_path = SMOKE_STATE if args.smoke else FORMAL_STATE
    status = describe_status(state_path)
    if args.json:
        print(json.dumps(status, indent=2, sort_keys=True))
    else:
        print(
            f"status={status.get('observed_status', status.get('status'))} "
            f"controller_alive={status.get('controller_alive', False)} "
            f"controller_pid={status.get('controller_pid', 'n/a')} "
            f"child_pid={status.get('child_pid', 'n/a')} "
            f"exit_code={status.get('child_return_code', 'n/a')} "
            f"run_id={status.get('run_id', 'n/a')} log={status.get('log_path', 'n/a')}"
        )
    return 0


def show_tail(args: argparse.Namespace) -> int:
    state = load_json(SMOKE_STATE if args.smoke else FORMAL_STATE)
    if not state:
        print("NO_RUN_STATE")
        return 0
    log_path = Path(state.get("log_path", ""))
    if not log_path.is_file():
        print(f"LOG_NOT_FOUND {log_path}")
        return 1
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    for line in lines[-args.lines :]:
        print(line)
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="subcommand", required=True)
    start = commands.add_parser("start", help="detach the serial formal all/lookup/neighborhood runner")
    start.add_argument("--phase", choices=("all", "quantization", "lookup", "neighborhood", "prepare-inputs"), default="all")
    start.add_argument("--backend", choices=("cuda",), default="cuda")
    start.add_argument("--device", type=int, default=0)
    start.set_defaults(function=start_formal)

    status = commands.add_parser("status", help="inspect controller PID, command fingerprint, and run state")
    status.add_argument("--smoke", action="store_true", help="show NONFORMAL detach smoke status instead")
    status.add_argument("--json", action="store_true")
    status.set_defaults(function=show_status)

    tail = commands.add_parser("tail", help="show the current run controller log tail")
    tail.add_argument("--smoke", action="store_true")
    tail.add_argument("--lines", type=int, default=40)
    tail.set_defaults(function=show_tail)

    smoke = commands.add_parser("smoke", help="run a seconds-long NONFORMAL detached marker check")
    smoke.add_argument("--delay", type=float, default=6.0)
    smoke.set_defaults(function=start_smoke)

    return parser.parse_args()


def main() -> int:
    try:
        if len(sys.argv) >= 2 and sys.argv[1] == "__controller":
            internal = argparse.ArgumentParser(add_help=False)
            internal.add_argument("--request", required=True, type=Path)
            controller_args = internal.parse_args(sys.argv[2:])
            return controller_main(controller_args.request)
        args = parse_args()
        return int(args.function(args))
    except Exception as error:
        print(f"LAUNCHER_ERROR {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
