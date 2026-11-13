"""Stage a reviewable candidate on Instabox; never run an OKC check or submission."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

from serving.common import (API, ROOT, contract_identity, digest, get_json, now,
                            remote, remote_okc, settings, write_json)
from serving.report_experiment import summarize
from serving.validate import parse_flags, validate_patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate")
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    directory = ROOT / "candidates" / args.candidate
    manifest = json.loads((directory / "manifest.json").read_text())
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
    flags = parse_flags((directory / "flags").read_text())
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
    checkout = cfg["remote_workspace"] + "/sglang"
    head = remote(shlex.join(["git", "-C", checkout, "rev-parse", "HEAD"]))
    clean = remote(shlex.join(["git", "-C", checkout, "status", "--porcelain"]))
    if head.returncode or head.stdout.strip() != manifest["base"] or clean.returncode or clean.stdout.strip():
        raise SystemExit("Remote checkout must be clean at the candidate's pinned base")
    folder = cfg["remote_workspace"] + "/candidates/" + args.candidate
    target = folder + "/patch.diff"
    mkdir = remote(shlex.join(["mkdir", "-p", folder]))
    if mkdir.returncode:
        raise SystemExit(mkdir.stderr)
    # Windows subprocess text mode translates LF to CRLF on stdin. Transfer exact bytes.
    upload = subprocess.run(cfg["ssh"] + ["cat > " + shlex.quote(target)], input=patch,
                            capture_output=True, timeout=60)
    if upload.returncode:
        raise SystemExit(upload.stderr.decode(errors="replace"))
    checksum = remote(shlex.join(["sha256sum", target]))
    if checksum.returncode or checksum.stdout.split()[0] != manifest["patch_sha256"]:
        raise SystemExit("Remote artifact hash mismatch")
    apply = remote(shlex.join(["git", "-C", checkout, "apply", "--check", target]))
    if apply.returncode:
        raise SystemExit(apply.stderr)
    users = 1 if manifest["family"] == "dflash" else 16
    record = {"prepared_at": now(), "candidate": args.candidate, "patch_sha256": manifest["patch_sha256"],
              "remote_path": target, "evidence": str(args.evidence), "users": users,
              "base_commit": manifest["base"], "flag_overrides": flags,
              "critical_contract_sha256": digest(contract_identity(live)),
              "account": {k: account.get(k) for k in ("limits", "resets_at", "serving_priority")},
              "check_command": shlex.join([cfg["okc"], "serve", "check", target, "--users", str(users), "--no-wait"]),
              "status": "AWAITING_INDIVIDUAL_USER_PERMISSION", "official_quota_consumed": 0}
    write_json(directory / "official-prepared.json", record)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
