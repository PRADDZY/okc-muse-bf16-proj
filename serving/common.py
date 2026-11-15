"""Shared configuration, safe reporting, and read-only authenticated clients."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile
import time
from datetime import datetime, timezone
import requests

ROOT = Path(__file__).resolve().parent
API = "https://openkernelchallenge.dev/api/v1"


def now():
    return datetime.now(timezone.utc).isoformat()


def settings():
    return json.loads((ROOT / "settings.json").read_text(encoding="utf-8"))


def _retry_file_permission(operation, retry_delays):
    while True:
        try:
            return operation()
        except PermissionError:
            # Windows readers can briefly deny replacement/deletion of a file.
            delay = next(retry_delays, None)
            if delay is None:
                raise
            time.sleep(delay)


def write_json(path, value):
    path = Path(path)
    payload = json.dumps(value, indent=2, ensure_ascii=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    failure = None
    # Share the 1.9-second retry budget between publication and cleanup.
    retry_delays = iter([0.1] * 19)
    try:
        # A unique sibling also prevents concurrent writers from replacing or
        # cleaning up one another's pending report. Close before Windows rename.
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=path.name + ".", suffix=".tmp", delete=False) as pending:
            tmp = Path(pending.name)
            pending.write(payload)
        _retry_file_permission(lambda: tmp.replace(path), retry_delays)
    except BaseException as exc:
        failure = exc
        raise
    finally:
        if tmp is not None:
            try:
                _retry_file_permission(lambda: tmp.unlink(missing_ok=True), retry_delays)
            except OSError as cleanup_error:
                if failure is None:
                    raise
                # Preserve the publication error if cleanup itself is denied.
                failure.add_note(f"Could not remove temporary report {tmp}: {cleanup_error}")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def get_json(url, **kwargs):
    response = requests.get(url, timeout=45, **kwargs)
    response.raise_for_status()
    return response.json()


def run(args, timeout=60, input=None, cwd=None):
    return subprocess.run(args, input=input, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout, cwd=cwd)


def remote(command, timeout=60, input=None):
    return run(settings()["ssh"] + [command], timeout, input)


def remote_okc(*args):
    return remote(shlex.join([settings()["okc"], *args]))


def version(text):
    match = re.search(r"(?<!\d)(\d+)\.(\d+)\.(\d+)\b", text)
    return tuple(map(int, match.groups())) if match else (0, 0, 0)


def contract_identity(contract):
    return {key: contract[key] for key in ("base", "rules", "launch", "launch_flags", "rungs", "min_cli")}


def daytona_credentials():
    """Never return credentials to a report or put them into command arguments."""
    key = os.environ.get("DAYTONA_API_KEY")
    if key:
        return {"api_key": key, "api_url": os.environ.get("DAYTONA_API_URL", "https://app.daytona.io/api"),
                "organization_id": os.environ.get("DAYTONA_ORGANIZATION_ID")}
    if os.name == "nt":
        path = Path(os.environ["APPDATA"]) / "daytona/config.json"
    else:
        path = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "daytona/config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    profile = next(p for p in config["profiles"] if p["id"] == config["activeProfile"])
    api = profile["api"]
    result = {"api_url": api["url"], "organization_id": profile.get("activeOrganizationId")}
    if api.get("key"):
        result["api_key"] = api["key"]
    else:
        token = api["token"]
        expiry = datetime.fromisoformat(token["expiresAt"].replace("Z", "+00:00"))
        if expiry <= datetime.now(timezone.utc):
            raise RuntimeError("Daytona OAuth expired; complete daytona login")
        result["jwt_token"] = token["accessToken"]
    return result


def daytona_get(path):
    credentials = daytona_credentials()
    headers = {"Authorization": "Bearer " + (credentials.get("api_key") or credentials["jwt_token"])}
    if credentials.get("organization_id"):
        headers["X-Daytona-Organization-ID"] = credentials["organization_id"]
    return get_json(credentials["api_url"].rstrip("/") + path, headers=headers)


def daytona_client():
    from daytona import Daytona, DaytonaConfig
    return Daytona(DaytonaConfig(**daytona_credentials(),
                                use_deprecated_polling=settings().get("daytona_polling_only", False)))


def safe_error(exc):
    # Auth/library exceptions can contain signed URLs or credentials. Report type/status only.
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None) or getattr(exc, "status_code", None)
    return type(exc).__name__ + (f" HTTP {status}" if status else "")
