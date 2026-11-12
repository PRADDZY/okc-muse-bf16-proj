"""Conservative structural checks. Numerical correctness and source review are separate."""
from __future__ import annotations
import fnmatch
from pathlib import PurePosixPath
import re
import shlex


def validate_patch(data: bytes, rules: dict):
    errors = []
    if len(data) > rules["max_patch_bytes"]:
        errors.append("Patch exceeds byte limit")
    if not data.strip():
        return errors + ["No candidate patch: file is empty"]
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return errors + ["Patch is not readable UTF-8 source"]
    if "\x00" in text:
        errors.append("NUL byte in source patch")
    paths = []
    has_hunk = False
    new_file = False
    additions = 0
    for line in text.splitlines():
        if line.startswith("diff --git "):
            if new_file and additions == 0:
                errors.append("Empty new source file forbidden")
            new_file, additions = False, 0
            try:
                fields = shlex.split(line)
                if len(fields) != 4 or not fields[2].startswith("a/") or not fields[3].startswith("b/"):
                    raise ValueError()
                left, right = fields[2][2:], fields[3][2:]
                if left != right:
                    errors.append("Renamed or mismatched patch path")
                paths.extend((left, right))
            except ValueError:
                errors.append("Malformed diff header")
        if line.startswith(("--- ", "+++ ")):
            value = line[4:].split("\t", 1)[0]
            if value != "/dev/null":
                try:
                    parts = shlex.split(value)
                    if len(parts) != 1 or not parts[0].startswith(("a/", "b/")):
                        raise ValueError()
                    paths.append(parts[0][2:])
                except ValueError:
                    errors.append("Malformed file header")
        if line.startswith(("rename from ", "rename to ", "copy from ", "copy to ", "old mode ", "new mode ",
                            "GIT binary patch", "Binary files ")):
            errors.append("Forbidden rename, copy, mode change or binary patch")
        if line.startswith("new file mode ") and line != "new file mode 100644":
            errors.append("New files must be ordinary source files")
        if line.startswith("new file mode "):
            new_file = True
        if line.startswith("index ") and line.endswith((" 120000", " 160000")):
            errors.append("Symlink or gitlink change forbidden")
        if line.startswith("deleted file mode ") and line.endswith("120000"):
            errors.append("Symlink change forbidden")
        if line.startswith("+") and not line.startswith("+++ ") and len(line[1:]) > rules["max_line_chars"]:
            errors.append("Added line exceeds character limit")
        if line.startswith("+") and not line.startswith("+++ "):
            additions += 1
        has_hunk |= line.startswith("@@ ")
    if new_file and additions == 0:
        errors.append("Empty new source file forbidden")
    if not paths or not has_hunk:
        errors.append("Patch needs source paths and a nonempty hunk")
    for path in set(paths):
        if ("\\" in path or any(p in ("", ".", "..") for p in path.split("/"))
                or not path.startswith(rules["allowed_prefix"])
                or any(path.startswith(p) for p in rules["forbidden_prefixes"])
                or PurePosixPath(path).suffix not in rules["allowed_suffixes"]):
            errors.append("Forbidden path: " + path)
    for word in rules.get("forbidden_words", []):
        if word in text:
            errors.append("Patch contains a forbidden judge identifier")
    return sorted(set(errors))


def parse_flags(text: str):
    result = {}
    for line in text.splitlines():
        fields = shlex.split(line, comments=True)
        if not fields:
            continue
        if fields[0] == "--no":
            if len(fields) != 2:
                raise ValueError("Drop syntax is --no name")
            name, value = "--" + fields[1].removeprefix("--"), None
        else:
            name, sep, inline = fields[0].partition("=")
            if (sep and len(fields) != 1) or len(fields) > 2:
                raise ValueError("One flag and one optional value per line")
            value = inline if sep else (fields[1] if len(fields) == 2 else "")
            if value.startswith("--"):
                raise ValueError("A second flag cannot be used as a value")
        if not re.fullmatch(r"--[a-z][a-z0-9-]*", name) or name in result:
            raise ValueError("Malformed or duplicate flag")
        result[name] = value
    return result


def validate_flags(flags: dict, contract: dict):
    errors = []
    for name in flags:
        for reason, patterns in contract["launch_flags"]["denied"].items():
            if any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns):
                errors.append(f"{name}: {reason}")
    return errors
