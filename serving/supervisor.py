"""Process-level deadlines for SDK calls that can block in Windows socket code."""
import contextlib
import json
import multiprocessing
from pathlib import Path
import time
import traceback

from serving.common import ROOT, now, safe_error, write_json


def read_report(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _entry(worker, output, run_id):
    private = ROOT / "private"
    private.mkdir(exist_ok=True)
    with (private / ("controller-" + run_id + ".log")).open("w", encoding="utf-8") as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            try:
                worker(output, run_id)
            except BaseException:
                traceback.print_exc()
                raise


def _cleanup(output, run_id):
    from serving.common import daytona_client
    from serving.storage_smoke import cleanup_run
    result = {}
    try:
        result["remaining_sandboxes"] = cleanup_run(daytona_client(), run_id)
    except Exception as exc:
        result["cleanup_error"] = safe_error(exc)
    write_json(output, result)


def supervise(worker, output, run_id, phase_limits, total_seconds, *, reconcile=True):
    """Kill a stuck worker independently of SDK timers; then reconcile its run label."""
    output = str(Path(output).resolve())
    ctx = multiprocessing.get_context("spawn")
    process = ctx.Process(target=_entry, args=(worker, output, run_id))
    process.start()
    started = phase_started = time.monotonic()
    phase = None
    failure = None
    try:
        while process.is_alive():
            report = read_report(output)
            current = report.get("phase", "initializing")
            if current != phase:
                phase, phase_started = current, time.monotonic()
                print("phase=" + phase, flush=True)
            if time.monotonic() - started > total_seconds:
                failure = "Independent total runtime limit reached"
                break
            if time.monotonic() - phase_started > phase_limits.get(phase, 120):
                failure = "Independent deadline reached during " + phase
                break
            process.join(timeout=0.25)
    except KeyboardInterrupt:
        failure = "Controller interrupted"
    finally:
        if process.is_alive():
            process.terminate()
            process.join(timeout=10)
            if process.is_alive():
                process.kill()
                process.join(timeout=10)
    report = read_report(output)
    if failure or process.exitcode != 0 or report.get("status") not in ("PASS", "FAIL", "BLOCKED"):
        report.update(status="FAIL", error=failure or "Worker exited without a completed report")
    # A worker can die after create succeeds but before its response is saved.
    if reconcile and report.get("remaining_sandboxes") != 0:
        cleanup_output = str(ROOT / "private" / ("cleanup-" + run_id + ".json"))
        cleanup = ctx.Process(target=_cleanup, args=(cleanup_output, run_id))
        cleanup.start()
        cleanup.join(timeout=180)
        if cleanup.is_alive():
            cleanup.terminate()
            cleanup.join(timeout=10)
            report["cleanup_error"] = "Independent cleanup deadline reached; check run label manually"
        else:
            report.update(read_report(cleanup_output) or {"cleanup_error": "Cleanup produced no report"})
        if report.get("remaining_sandboxes") != 0 or report.get("cleanup_error"):
            report["status"] = "FAIL"
    report.update(finished_at=now(), supervised_elapsed_seconds=time.monotonic() - started)
    write_json(output, report)
    return report
