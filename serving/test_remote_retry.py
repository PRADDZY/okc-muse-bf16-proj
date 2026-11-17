"""CPU-only retry classification and actual local-shell launch contracts."""
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

from serving.remote_retry import is_transient, launch_once_command, retry_read


class DaytonaConnectionError(Exception):
    pass


class DaytonaTimeoutError(Exception):
    pass


def http_error(status, *, response=False):
    error = DaytonaConnectionError("message deliberately not parsed")
    if response:
        error.response = SimpleNamespace(status_code=status)
    else:
        error.status_code = status
    return error


def local_shell():
    # Prefer Git's real local shell over WindowsApps' WSL launcher.
    for path in (Path("C:/Program Files/Git/bin/bash.exe"), Path("/bin/sh")):
        if path.is_file():
            return str(path)
    return shutil.which("sh")


class RetryTests(unittest.TestCase):
    def test_three_retries_then_success(self):
        calls, delays = [], []
        def operation():
            calls.append(1)
            if len(calls) < 4:
                raise DaytonaConnectionError()
            return b"result"
        self.assertEqual(retry_read(operation, sleep=delays.append), b"result")
        self.assertEqual((len(calls), delays), (4, [1, 2, 4]))

    def test_exhaustion_preserves_last_exception_and_never_sleeps_after_last_attempt(self):
        errors, sleeps = [], []
        def operation():
            error = DaytonaTimeoutError()
            errors.append(error)
            raise error
        with self.assertRaises(DaytonaTimeoutError) as raised:
            retry_read(operation, sleep=sleeps.append)
        self.assertIs(raised.exception, errors[-1])
        self.assertEqual((len(errors), sleeps), (4, [1, 2, 4]))

    def test_http_statuses_and_numeric_strings(self):
        for status in (429, 502, 503, 504):
            for value in (status, str(status)):
                for response in (False, True):
                    self.assertTrue(is_transient(http_error(value, response=response)))
        error = Exception()
        error.status = "503"  # Generated OpenAPI ApiException uses .status.
        self.assertTrue(is_transient(error))

    def test_auth_and_nontransient_are_never_retried(self):
        for status in (400, 401, "401", 403, "403", 404, 409, 500):
            calls = []
            error = http_error(status)
            def operation():
                calls.append(1)
                raise error
            with self.assertRaises(DaytonaConnectionError):
                retry_read(operation, sleep=lambda _: self.fail("unexpected retry"))
            self.assertEqual(len(calls), 1)
        self.assertFalse(is_transient(ValueError("HTTP 503 is just text")))
        self.assertFalse(is_transient(PermissionError()))

    def test_wrapped_auth_overrides_transport_failure(self):
        outer = DaytonaConnectionError()
        outer.__cause__ = http_error(401)
        self.assertFalse(is_transient(outer))
        wrapped = RuntimeError()
        wrapped.__cause__ = TimeoutError()
        self.assertTrue(is_transient(wrapped))
        wrapped.__cause__.__context__ = wrapped  # Cyclic exception links terminate.
        self.assertTrue(is_transient(wrapped))

    def test_retry_budget_rejected_before_operation(self):
        for count in (-1, 4, 3.0, True):
            with self.assertRaises(ValueError):
                retry_read(lambda: self.fail("operation should not run"), retries=count)


@unittest.skipUnless(local_shell(), "a local POSIX shell is required")
class LaunchTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="okc-retry-test-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def command(self, argv, **paths):
        return launch_once_command(argv, lock_path=paths.get("lock", "run.lock"),
            log_path=paths.get("log", "run.log"), exit_path=paths.get("exit", "run.exit"))

    def execute(self, command):
        return subprocess.run([local_shell(), "-c", command], cwd=self.root,
                              capture_output=True, timeout=10)

    def test_response_loss_resubmits_without_duplicate_or_exit_overwrite(self):
        command = self.command(["sh", "-c", "printf 'executed\\n' >> calls; printf first-log; exit 7"])
        submitted = []
        def submit():
            result = self.execute(command)
            submitted.append(result)
            if len(submitted) == 1:
                raise DaytonaConnectionError("lost response after accepted command")
            return result
        retry_read(submit, sleep=lambda _: None)
        self.assertEqual(len(submitted), 2)
        self.assertEqual((self.root / "calls").read_text(), "executed\n")
        self.assertEqual((self.root / "run.log").read_text(), "first-log")
        self.assertEqual((self.root / "run.exit").read_text(), "7\n")
        self.assertEqual([r.returncode for r in submitted], [7, 0])

    def test_concurrent_submissions_execute_only_one_winner(self):
        command = self.command(["sh", "-c", "printf 'executed\\n' >> calls; sleep 0.2; exit 9"])
        processes = [subprocess.Popen([local_shell(), "-c", command], cwd=self.root,
                      stdout=subprocess.PIPE, stderr=subprocess.PIPE) for _ in range(2)]
        for process in processes:
            process.communicate(timeout=10)
        self.assertEqual(sorted(p.returncode for p in processes), [0, 9])
        self.assertEqual((self.root / "calls").read_text(), "executed\n")
        self.assertEqual((self.root / "run.exit").read_text(), "9\n")

    def test_arguments_and_paths_preserve_shell_metacharacters(self):
        values = ["", "a b", "one'two", 'a"b', "line1\nline2", "$(touch injected)", "`touch injected2`", "$HOME", "\\literal"]
        command = self.command(["sh", "-c", 'printf "%s\\0" "$@"', "argv0", *values],
            lock="a b'$.lock", log="a b'$.log", exit="a b'$.exit")
        result = self.execute(command)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.root / "a b'$.log").read_bytes(), b"\0".join(v.encode() for v in values) + b"\0")
        self.assertFalse((self.root / "injected").exists())
        self.assertFalse((self.root / "injected2").exists())

    def test_existing_exit_and_log_are_preserved(self):
        (self.root / "run.exit").write_text("19\n")
        (self.root / "run.log").write_text("original")
        result = self.execute(self.command(["sh", "-c", "touch should-not-run"]))
        self.assertEqual(result.returncode, 0)
        self.assertEqual((self.root / "run.exit").read_text(), "19\n")
        self.assertEqual((self.root / "run.log").read_text(), "original")
        self.assertFalse((self.root / "should-not-run").exists())

    def test_claimed_lock_without_completion_is_not_restarted(self):
        (self.root / "run.lock").mkdir()
        result = self.execute(self.command(["sh", "-c", "touch should-not-run"]))
        self.assertEqual(result.returncode, 0)
        self.assertFalse((self.root / "run.exit").exists())
        self.assertFalse((self.root / "should-not-run").exists())

    def test_command_not_found_publishes_127_once(self):
        command = self.command(["s031-command-that-does-not-exist"])
        self.assertEqual(self.execute(command).returncode, 127)
        self.assertEqual((self.root / "run.exit").read_text(), "127\n")
        self.assertEqual(self.execute(command).returncode, 0)
        self.assertEqual((self.root / "run.exit").read_text(), "127\n")


if __name__ == "__main__":
    unittest.main()
