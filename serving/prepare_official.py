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


def validation_families(manifest):
    families = manifest.get("validation_families")
    if families is None:
        if manifest["family"] == "foundation_composite":
            raise SystemExit("Composite manifest must declare its validation families")
        families = [manifest["family"]]
    if (not isinstance(families, list) or not families
            or any(not isinstance(family, str) or not family
                   or family == "foundation_composite" for family in families)
            or len(set(families)) != len(families)):
        raise SystemExit("Validation families must be distinct concrete subsystem names")
    return families


def validate_evidence(candidate, manifest, paths):
    """Require one qualifying exact-artifact report for every declared subsystem."""
    required = validation_families(manifest)
    receipts = {}
    for path in paths:
        data = path.read_bytes()
        run = json.loads(data)
        if run.get("candidate") != candidate or run.get("patch_sha256") != manifest["patch_sha256"]:
            raise SystemExit("Evidence does not match this exact candidate: " + str(path))
        family = run.get("family")
        if family not in required:
            raise SystemExit("Unrelated evidence family: " + str(family))
        if family in receipts:
            raise SystemExit("Duplicate evidence family: " + family)
        if run.get("benchmark_family") not in (None, family):
            raise SystemExit("Evidence benchmark family disagrees with its recorded family")
        if run.get("artifact_family", manifest["family"]) != manifest["family"]:
            raise SystemExit("Evidence artifact family does not match the candidate manifest")
        if run.get("base_commit") != manifest["base"]:
            raise SystemExit("Evidence base commit does not match the candidate")
        if run.get("comparison_parent") != manifest.get("comparison_parent"):
            raise SystemExit("Evidence comparison parent does not match the candidate")
        sessions = [session for session in sorted(path.with_suffix("").glob("session-*.json"))
                    if ".trace." not in session.name]
        session_hashes = {}
        if len(sessions) != 2:
            raise SystemExit("Evidence requires two fresh process reports: " + str(path))
        for session in sessions:
            session_bytes = session.read_bytes()
            record = json.loads(session_bytes)
            if record.get("family") != family or record.get("status") != "PASS":
                raise SystemExit("Session family/status disagrees with qualifying evidence: " + str(session))
            session_hashes[session.name] = hashlib.sha256(session_bytes).hexdigest()
        evidence = summarize(path)
        if evidence["decision"] != "LOCAL_SURVIVOR_REQUIRES_OFFICIAL_CHECK":
            raise SystemExit("Resolve the component evidence before staging an official run: " + family)
        receipts[family] = {"family": family, "path": str(path),
                            "report_sha256": hashlib.sha256(data).hexdigest(),
                            "session_sha256": session_hashes, "decision": evidence["decision"]}
    missing = [family for family in required if family not in receipts]
    if missing:
        raise SystemExit("Missing evidence families: " + ", ".join(missing))
    return [receipts[family] for family in required]


def resolve_contract(users, *, cached_contract=False, snapshot_path=None):
    """Cached mode never fetches HTTP and never certifies the live open state."""
    path = snapshot_path or ROOT / "snapshots/contract.json"
    snapshot_bytes = path.read_bytes()
    snapshot = json.loads(snapshot_bytes)
    contract = snapshot["contract"]
    critical_hash = digest(contract_identity(contract))
    if snapshot.get("critical_sha256", critical_hash) != critical_hash:
        raise SystemExit("Cached contract identity does not match its recorded hash")
    metadata = {"contract_mode": "cached_snapshot" if cached_contract else "live_verified",
                "live_contract_verified": not cached_contract,
                "live_open_verified": not cached_contract,
                "contract_snapshot": {"path": str(path),
                    "file_sha256": hashlib.sha256(snapshot_bytes).hexdigest(),
                    "critical_contract_sha256": critical_hash,
                    "observed_at": snapshot.get("observed_at"), "source": snapshot.get("source"),
                    "open_at_snapshot": contract.get("open")}}
    if cached_contract:
        effective = contract
    else:
        effective = get_json(API + "/serving")
        if contract_identity(effective) != contract_identity(contract):
            raise SystemExit("Official contract changed; review it before staging")
        if not effective.get("open"):
            raise SystemExit("Serving track is closed")
    if users not in effective["check"]["users"]:
        label = "cached" if cached_contract else "live"
        raise SystemExit("Requested load is not supported by the " + label + " contract")
    metadata["critical_contract_sha256"] = digest(contract_identity(effective))
    return effective, metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate")
    parser.add_argument("--evidence", type=Path, required=True, action="append",
                        help="Run report for one declared validation family; repeat for composites")
    parser.add_argument("--users", type=int, choices=(1, 4, 16, 32))
    parser.add_argument("--attempt", help="Unique preparation ID; defaults to the UTC timestamp")
    parser.add_argument("--check-review", type=Path,
                        help="Explicit CHECK-only review receipt; revalidated without changing the default evidence decision")
    parser.add_argument("--memory-review", type=Path,
                        help="Exact S037 loading-memory qualification for an L16 CHECK only")
    parser.add_argument("--cached-contract", action="store_true",
                        help="Use the local contract snapshot without fetching HTTP; live open state stays "
                             "unverified. Read-only account status and SSH staging checks still run.")
    args = parser.parse_args(argv)
    directory = ROOT / "candidates" / args.candidate
    if directory.resolve().parent != (ROOT / "candidates").resolve():
        raise SystemExit("Candidate must name a direct candidate directory")
    attempt = args.attempt or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    record_path = preparation_path(directory, attempt)
    manifest = json.loads((directory / "manifest.json").read_text())
    families = validation_families(manifest)
    users = args.users if args.users is not None else (
        1 if all(family in ("dflash", "selector", "draft_kv", "draft_kv_prefix")
                 for family in families) else 16)
    patch = (directory / "patch.diff").read_bytes()
    if hashlib.sha256(patch).hexdigest() != manifest["patch_sha256"]:
        raise SystemExit("Candidate hash mismatch")
    if args.memory_review:
        if args.check_review or len(args.evidence) != 1 or users != 16:
            raise SystemExit("Memory review requires one exact-artifact evidence report and L16, without another review")
        from serving.review_loading_memory import validate_review_receipt
        evidence = validate_review_receipt(args.memory_review, args.evidence[0], args.candidate, manifest)
    elif args.check_review:
        if len(args.evidence) != 1:
            raise SystemExit("A reviewed grouped check requires exactly one exact-artifact report")
        from serving.review_grouped_check import validate_review_receipt
        evidence = validate_review_receipt(args.check_review, args.evidence[0], args.candidate, manifest)
    else:
        evidence = validate_evidence(args.candidate, manifest, args.evidence)
    contract, contract_metadata = resolve_contract(users, cached_contract=args.cached_contract)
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
              "remote_path": target,
              "evidence": str(args.evidence[0]) if len(args.evidence) == 1 else [str(path) for path in args.evidence],
              "evidence_reports": evidence, "validation_families": families, "users": users,
              "attempt": attempt, "working_directory": folder, "flags_sha256": flags_sha256,
              "base_commit": manifest["base"], "flag_overrides": flags,
              **contract_metadata,
              "account": {k: account.get(k) for k in ("limits", "resets_at", "serving_priority")},
              "check_argv": [cfg["okc"], "serve", "check", target, "--users", str(users), "--no-wait"],
              "check_command": "cd " + shlex.quote(folder) + " && " + shlex.join(
                  [cfg["okc"], "serve", "check", target, "--users", str(users), "--no-wait"]),
              "status": "PREPARED_CHECK_ONLY_REVIEW" if (args.check_review or args.memory_review) else "AWAITING_INDIVIDUAL_USER_PERMISSION",
              "official_quota_consumed": 0}
    write_json(record_path, record)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
