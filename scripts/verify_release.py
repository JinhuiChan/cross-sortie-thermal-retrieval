#!/usr/bin/env python3
"""Offline integrity, AST syntax, release-checksum, and structural privacy audit.

Uses generic structural regexes (zero hardcoded personal identifiers) and scans EVERY text file
in the repository including this script itself. Optionally accepts `--extra-patterns-file` pointing
to an out-of-repo private checklist during pre-release auditing.
"""

import argparse
import ast
import hashlib
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO / "results/manifests/release_sha256.json"

# Purely generic structural patterns (safe to publish; scans this file too)
STRUCTURAL_PATTERNS = [
    (re.compile(r"/home/[a-zA-Z0-9._-]+/"), "unredacted Linux home path"),
    (re.compile(r"/Users/[a-zA-Z0-9._-]+/"), "unredacted macOS home path"),
    (re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+[A-Za-z0-9._-]+"), "unredacted Windows user path"),
    (re.compile(r"\b(?:10|115|172|192)\.(?:\d{1,3}\.){2}\d{1,3}\b"), "hardcoded host IPv4 address"),
    (re.compile(r"[A-Za-z0-9._%+-]+@(?:qq|163|126|gmail|outlook|hotmail|yahoo)\.com\b", re.I), "personal email"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"), "PEM private key block"),
    (re.compile(r"(?:password|passwd|secret_key|api_key)\s*[:=]\s*['\"][^'\"]{6,}['\"]", re.I), "inline secret literal"),
    (re.compile(r"<" + r"SCRATCH_DIR" + r">"), "deprecated scratch placeholder"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_extra_patterns(path: Path | None) -> list[tuple[re.Pattern, str]]:
    if path is None:
        return []
    extra = []
    for idx, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        extra.append((re.compile(re.escape(line)), f"private checklist pattern #{idx}"))
    return extra


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify public release checksums, AST syntax, and privacy hygiene.")
    ap.add_argument("--extra-patterns-file", type=Path, default=None,
                    help="Optional out-of-repo file with one literal string per line to forbid.")
    args = ap.parse_args()

    errors = []
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    files = manifest["files"]

    # 1. Verify every pinned JSON release SHA-256 and JSON parse
    checked_json = 0
    for rel, meta in sorted(files.items()):
        p = REPO / rel
        if not p.exists():
            errors.append(f"Missing manifest file: {rel}")
            continue
        actual = sha256_file(p)
        expected = meta["release_sha256"]
        if actual != expected:
            errors.append(f"SHA-256 mismatch for {rel}: expected {expected[:16]}, got {actual[:16]}")
        try:
            json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"Invalid JSON in {rel}: {exc}")
        checked_json += 1

    # 2. Verify every Python script parses cleanly
    checked_py = 0
    for py in sorted(REPO.rglob("*.py")):
        if ".git" in py.parts or "build" in py.parts:
            continue
        try:
            ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        except SyntaxError as exc:
            errors.append(f"Syntax error in {py.relative_to(REPO)}: {exc}")
        checked_py += 1

    # 3. Privacy & secret scan across ALL text files (INCLUDING this script itself!)
    patterns = list(STRUCTURAL_PATTERNS) + load_extra_patterns(args.extra_patterns_file)
    scanned = 0
    for p in sorted(REPO.rglob("*")):
        if not p.is_file() or ".git" in p.parts or "build" in p.parts:
            continue
        if p.suffix.lower() in {".pdf", ".png", ".jpg", ".jpeg", ".pth", ".zip", ".gz"}:
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        scanned += 1
        for pat, label in patterns:
            # Skip regex definition lines inside this script itself only if literal regex syntax
            for lineno, line in enumerate(text.splitlines(), 1):
                if p.resolve() == Path(__file__).resolve() and "re.compile(" in line:
                    continue
                if pat.search(line):
                    errors.append(f"Forbidden {label} in {p.relative_to(REPO)}:{lineno}")

    if errors:
        print("RELEASE VERIFICATION FAILED:")
        for e in errors:
            print(f"  - {e}")
        return 1

    print(
        f"RELEASE VERIFICATION PASSED: {checked_json} JSON release checksums verified, "
        f"{checked_py} Python files AST-valid, {scanned} text files (including verifier itself) clean."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
