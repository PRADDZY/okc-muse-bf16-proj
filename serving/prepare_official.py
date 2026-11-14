"""Stage a reviewable candidate on Instabox; never run an OKC check or submission."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
from datetime import datetime, timezone

from serving.common import (API, ROOT, contract_identity, digest, get_json, now,
                            remote, remote_okc, settings, write_json)
from serving.report_experiment import summarize
from serving.validate import parse_flags, validate_patch


def preparation_path(directory, attempt):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", attempt):
        raise ValueError("Attempt ID must be a short filename-safe identifier")
    path = directory / "preparations" / (attempt + ".json")
    if path.exists():
        raise ValueError("Preparation already exists; use a new attempt ID")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate")
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--users", type=int, choices=(1, 4, 16, 32))
    parser.add_argument("--attempt", help="Unique preparation ID; defaults to the UTC timestamp")
    args = parser.parse_args()
    directory = ROOT / "candidates" / args.candidate
    if directory.resolve().parent != (ROOT / "candidates").resolve():
        raise SystemExit("Candidate must name a direct candidate directory")
    attempt = args.attempt or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    record_path = preparation_path(directory, attempt)
    manifest = json.loads((directory / "manifest.json").read_text())
    users = args.users if args.users is not None else (1 if manifest["family"] in
                                                      ("dflash", "selector", "draft_kv", "draft_kv_prefix") else 16)
    patch = (directory / "patch.diff").read_bytes()
    if hashlib.sha256(patch).hexdigest() != manifest["patch_sha256"]:
        raise SystemExit("Candidate hash mismatch")
    evidence = summarize(args.evidence)
    if evidence["candidate"] != args.candidate or evidence["patch_sha256"] != manifest["patch_sha256"]:
        raise SystemExit("Evidence does not match this exact candidate")
    if evidence["decision"] != "LOCAL_SURVIVOR_REQUIRES_OFFICIAL_CHECK":
        raise SystemExit("Resolve the component evidence before staging an official run")
    contract = json.loads((ROOT / "snapshots/contract.json").read_text())["contract"]
    live = get_json(API + "/serving")
    if contract_identity(live) != contract_identity(contract):
        raise SystemExit("Official contract changed; review it before staging")
    if not live.get("open"):
        raise SystemExit("Serving track is closed")
    if users not in live["check"]["users"]:
        raise SystemExit("Requested load is not supported by the live contract")
    flags_bytes = (directory / "flags").read_bytes()
    flags = parse_flags(flags_bytes.decode("utf-8"))
    if flags:
        raise SystemExit("This source-only staging command cannot silently omit flag overrides")
    errors = validate_patch(patch, contract["rules"])
    if errors:
        raise SystemExit(errors)
    cfg = settings()
    status = remote_okc("serve", "status", "--json")
    if status.returncode:
        raise SystemExit("Read-only OKC account status failed")
    account = json.loads(status.stdout)
    if account.get("limits", {}).get("checks", {}).get("left", 0) <= 0:
        raise SystemExit("No check quota remains; wait for the account reset before staging")
    checkout = cfg["remote_workspace"] + "/sglang"
    head = remote(shlex.join(["git", "-C", checkout, "rev-parse", "HEAD"]))
    clean = remote(shlex.join(["git", "-C", checkout, "status", "--porcelain"]))
    if head.returncode or head.stdout.strip() != manifest["base"] or clean.returncode or clean.stdout.strip():
        raise SystemExit("Remote checkout must be clean at the candidate's pinned base")
    folder = cfg["remote_workspace"] + "/prepared/" + args.candidate + "/" + attempt
    target = folder + "/patch.diff"
    mkdir = remote(shlex.join(["mkdir", "-p", folder.rsplit("/", 1)[0]]))
    if mkdir.returncode:
        raise SystemExit(mkdir.stderr)
    mkdir = remote(shlex.join(["mkdir", folder]))
    if mkdir.returncode:
        raise SystemExit("Remote attempt directory exists or could not be created; no artifact overwritten")
    # Windows subprocess text mode translates LF to CRLF on stdin. Transfer exact bytes.
    upload = subprocess.run(cfg["ssh"] + ["cat > " + shlex.quote(target)], input=patch,
                            capture_output=True, timeout=60)
    if upload.returncode:
        raise SystemExit(upload.stderr.decode(errors="replace"))
    upload_flags = subprocess.run(cfg["ssh"] + ["cat > " + shlex.quote(folder + "/flags")],
                                  input=flags_bytes, capture_output=True, timeout=60)
    if upload_flags.returncode:
        raise SystemExit("Could not upload exact flags bytes")
    checksum = remote(shlex.join(["sha256sum", target]))
    if checksum.returncode or checksum.stdout.split()[0] != manifest["patch_sha256"]:
        raise SystemExit("Remote artifact hash mismatch")
    flags_checksum = remote(shlex.join(["sha256sum", folder + "/flags"]))
    flags_sha256 = hashlib.sha256(flags_bytes).hexdigest()
    if flags_checksum.returncode or flags_checksum.stdout.split()[0] != flags_sha256:
        raise SystemExit("Remote flags hash mismatch")
    apply = remote(shlex.join(["git", "-C", checkout, "apply", "--check", target]))
    if apply.returncode:
        raise SystemExit(apply.stderr)
    record = {"prepared_at": now(), "candidate": args.candidate, "patch_sha256": manifest["patch_sha256"],
              "remote_path": target, "evidence": str(args.evidence), "users": users,
              "attempt": attempt, "working_directory": folder, "flags_sha256": flags_sha256,
              "base_commit": manifest["base"], "flag_overrides": flags,
              "critical_contract_sha256": digest(contract_identity(live)),
              "account": {k: account.get(k) for k in ("limits", "resets_at", "serving_priority")},
              "check_argv": [cfg["okc"], "serve", "check", target, "--users", str(users), "--no-wait"],
              "check_command": "cd " + shlex.quote(folder) + " && " + shlex.join(
                  [cfg["okc"], "serve", "check", target, "--users", str(users), "--no-wait"]),
              "status": "AWAITING_INDIVIDUAL_USER_PERMISSION", "official_quota_consumed": 0}
    write_json(record_path, record)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
