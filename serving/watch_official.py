"""Observe an already accepted OKC job. This module cannot submit or cancel jobs."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import time

from serving.common import now, remote_okc, safe_error, write_json

TERMINAL = frozenset({"done", "failed", "rejected", "duplicate"})
PENDING = frozenset({"queued", "running", "pending", "starting", "scheduled", "preparing"})


@contextmanager
def single_writer(directory):
    """An OS lock releases on process death; no stale PID guessing is necessary."""
    directory = Path(directory)
    handle = (directory / ".watch.lock").open("a+b")
    if handle.seek(0, os.SEEK_END) == 0:
        handle.write(b"0")
        handle.flush()
    handle.seek(0)
    acquired = False
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        acquired = True
        yield
    finally:
        if acquired:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_UN)
        handle.close()


def validate_identity(data, receipt):
    expected = {"id": receipt["job_id"], "board": "serving",
                "mode": receipt["kind"], "content_hash": receipt["server_content_hash"]}
    if not isinstance(data, dict) or any(data.get(k) != v for k, v in expected.items()):
        raise ValueError("Official response identity mismatch")
    if not isinstance(data.get("status"), str):
        raise ValueError("Official response has no status")


def terminal_ready(data):
    # A successful status can precede publication of the actual measurements.
    return data["status"] in TERMINAL and (data["status"] != "done" or data.get("result") is not None)


def append_event(directory, event):
    with (directory / "observations.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False) + "\n")


def observe_once(directory, receipt, query=remote_okc):
    # Failed jobs can have valid JSON on stdout and a nonzero CLI exit code.
    response = query("serve", "status", receipt["job_id"], "--json")
    data = json.loads(response.stdout)
    validate_identity(data, receipt)
    snapshot = {"observed_at": now(), "data": data}
    write_json(directory / "status-latest.json", snapshot)
    event = {"observed_at": snapshot["observed_at"], "job_id": data["id"],
             "status": data["status"], "has_result": data.get("result") is not None,
             "cli_returncode": response.returncode}
    if data["status"] not in PENDING | TERMINAL:
        event["warning"] = "Unknown status; continue observing this job"
    if data["status"] == "done" and data.get("result") is None:
        event["warning"] = "Terminal success reported; result publication is pending"
    if terminal_ready(data):
        # Never replace a recorded terminal response with later incidental output.
        terminal = directory / "terminal.json"
        if terminal.exists():
            raise FileExistsError("Terminal response already recorded")
        # The exclusive observer lock makes check + atomic replacement safe;
        # interruption during serialization cannot leave a partial terminal file.
        write_json(terminal, snapshot)
        event["terminal"] = True
    append_event(directory, event)
    return event


def watch(directory, *, poll_seconds=60, query=remote_okc, sleep=time.sleep, emit=None, once=False):
    directory = Path(directory)
    receipt = json.loads((directory / "request.json").read_text(encoding="utf-8"))
    if not receipt.get("job_id") or not receipt.get("server_content_hash"):
        raise ValueError("A receipt for an accepted job is required")
    if poll_seconds <= 0:
        raise ValueError("Polling interval must be positive")
    emit = emit or (lambda event: print(json.dumps(event), flush=True))
    with single_writer(directory):
        terminal = directory / "terminal.json"
        if terminal.exists():
            saved = json.loads(terminal.read_text(encoding="utf-8"))
            validate_identity(saved["data"], receipt)
            if not terminal_ready(saved["data"]):
                raise ValueError("Invalid saved terminal response")
            emit({"job_id": receipt["job_id"], "status": saved["data"]["status"],
                  "terminal": True, "already_recorded": True})
            return saved
        write_json(directory / ".watch-owner.json", {"pid": os.getpid(), "started_at": now(),
                                                    "job_id": receipt["job_id"]})
        failures = 0
        while True:
            try:
                event = observe_once(directory, receipt, query)
                failures = 0
            except (OSError, ValueError, TimeoutError) as exc:
                event = {"observed_at": now(), "job_id": receipt["job_id"],
                         "observation_error": safe_error(exc)}
                failures += 1
                append_event(directory, event)
            except Exception as exc:
                # Includes subprocess.TimeoutExpired; never expose auth-bearing stderr.
                event = {"observed_at": now(), "job_id": receipt["job_id"],
                         "observation_error": safe_error(exc)}
                failures += 1
                append_event(directory, event)
            emit(event)
            if event.get("terminal") or once:
                return event
            sleep(min(300, poll_seconds * 2 ** min(failures, 3)) if failures else poll_seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt_directory", type=Path)
    parser.add_argument("--poll-seconds", type=float, default=60)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    watch(args.receipt_directory, poll_seconds=args.poll_seconds, once=args.once)


if __name__ == "__main__":
    main()
