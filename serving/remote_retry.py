"""Bounded retries and duplicate-safe benchmark submission; no SDK mutations."""
from __future__ import annotations

from collections.abc import Callable, Sequence
import shlex
import time
from typing import TypeVar

T = TypeVar("T")
TRANSIENT_HTTP = frozenset({429, 502, 503, 504})
_TRANSIENT_TYPES = frozenset({
    "DaytonaConnectionError", "DaytonaTimeoutError", "TimeoutError",
    "Timeout", "TimeoutException", "ConnectTimeout", "ReadTimeout",
    "WriteTimeout", "PoolTimeout",
})


def is_transient(error: Exception) -> bool:
    """Classify SDK/transport errors without parsing potentially secret messages.

    Explicit HTTP statuses take precedence over transport class names, including
    wrapped causes. Authentication and all unlisted HTTP failures are terminal.
    """
    statuses, classes, seen = set(), set(), set()
    pending = [error]
    while pending and len(seen) < 16:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        classes.update(cls.__name__ for cls in type(current).__mro__)
        for owner in (current, getattr(current, "response", None)):
            for attribute in ("status_code", "status"):
                value = getattr(owner, attribute, None)
                try:
                    code = int(value)
                except (TypeError, ValueError, OverflowError):
                    continue
                if 100 <= code <= 599:
                    statuses.add(code)
        for wrapped in (getattr(current, "__cause__", None), getattr(current, "__context__", None)):
            if isinstance(wrapped, Exception):
                pending.append(wrapped)
    if statuses:
        return statuses <= TRANSIENT_HTTP
    return bool(classes & _TRANSIENT_TYPES)


def retry_read(operation: Callable[[], T], *, retries: int = 3,
               sleep: Callable[[float], None] = time.sleep) -> T:
    """Retry reads/downloads or caller-proven-idempotent operations only.

    Default: one initial attempt plus at most three retries, after 1/2/4 seconds.
    Never use this around sandbox creation, deletion, or an unguarded command.
    Resubmitting the *identical* ``launch_once_command`` is idempotent and safe.
    Timeouts on individual requests remain the caller's responsibility.
    """
    if not isinstance(retries, int) or isinstance(retries, bool) or not 0 <= retries <= 3:
        raise ValueError("retries must be an integer from 0 through 3")
    for attempt in range(retries + 1):
        try:
            return operation()
        except Exception as error:
            if attempt == retries or not is_transient(error):
                raise
            sleep(2 ** attempt)
    raise AssertionError("unreachable")


def launch_once_command(argv: Sequence[str], *, lock_path: str,
                        log_path: str, exit_path: str) -> str:
    """Return a POSIX-shell launch with an atomic, persistent mkdir lock.

    The winning process owns benchmark execution, log redirection and exit-file
    publication. Duplicates return zero without touching those files; the caller
    reads the published exit file for the benchmark's status. Paths and argv are
    shell-quoted with shlex. Use one unique lock/log/exit triple per logical run,
    and reuse the exact returned command when a submit response is lost.

    Exit publication uses a same-directory temporary plus an atomic hard link,
    so a reader cannot see a partial status and no process overwrites an existing
    exit file. A launcher killed after claiming the lock is *not* restarted:
    missing completion then requires diagnosis, never blind lock removal.
    """
    if isinstance(argv, (str, bytes)) or not argv:
        raise ValueError("argv must be a nonempty sequence of arguments")
    values = [*argv, lock_path, log_path, exit_path]
    if any(not isinstance(value, str) or "\0" in value for value in values):
        raise ValueError("arguments and paths must be strings without NUL")
    if not argv[0] or not all((lock_path, log_path, exit_path)):
        raise ValueError("executable and remote paths must be nonempty")
    if len({lock_path, log_path, exit_path, exit_path + ".pending"}) != 4:
        raise ValueError("lock, log, exit and temporary paths must be distinct")
    lock, log, done, temporary = map(shlex.quote, (lock_path, log_path, exit_path, exit_path + ".pending"))
    script = f"""if mkdir -- {lock}; then
    if [ -e {done} ] || [ -L {done} ]; then exit 0; fi
    if {shlex.join(argv)} > {log} 2>&1; then
        benchmark_status=0
    else
        benchmark_status=$?
    fi
    printf '%s\\n' "$benchmark_status" > {temporary} || exit 125
    if ! ln -- {temporary} {done}; then
        if [ ! -e {done} ] && [ ! -L {done} ]; then exit 125; fi
    fi
    exit "$benchmark_status"
elif [ -d {lock} ]; then
    exit 0
else
    exit 125
fi"""
    return shlex.join(["sh", "-c", script])
