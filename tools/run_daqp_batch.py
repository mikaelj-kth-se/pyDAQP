#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run DAQP trace generation for many problem JSON files."
    )
    parser.add_argument(
        "--pattern",
        default="examples/*.json",
        help="Glob pattern for problem files (default: examples/*.json).",
    )
    parser.add_argument(
        "--daqp-root",
        default="/Users/mikaelj/Documents/Codex/daqp",
        help="Path to local DAQP clone/build root.",
    )
    parser.add_argument(
        "--make-fixture",
        action="store_true",
        help="Also generate/refresh conformance fixtures.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Keep running remaining cases if one fails.",
    )
    parser.add_argument(
        "--name-prefix",
        default="",
        help="Optional prefix for generated case/fixture names.",
    )
    parser.add_argument(
        "--strict-ids",
        action="store_true",
        help="When generating fixtures, require exact add/remove ID matching.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    problems = sorted(repo_root.glob(args.pattern))
    if not problems:
        raise SystemExit(f"No files matched pattern: {args.pattern}")

    run_script = repo_root / "tools" / "run_daqp_case.py"

    ok = 0
    failed = 0
    for p in problems:
        name = f"{args.name_prefix}{p.stem}"
        cmd = [
            "python3",
            str(run_script),
            "--problem",
            str(p),
            "--name",
            name,
            "--daqp-root",
            args.daqp_root,
        ]
        if args.make_fixture:
            cmd += ["--make-fixture", "--fixture-name", name]
            if args.strict_ids:
                cmd.append("--strict-ids")

        print(f"[RUN] {p} -> {name}")
        proc = subprocess.run(cmd, cwd=str(repo_root))
        if proc.returncode == 0:
            ok += 1
            print(f"[OK ] {name}")
        else:
            failed += 1
            print(f"[ERR] {name} (exit={proc.returncode})")
            if not args.continue_on_error:
                break

    print(f"Summary: ok={ok} failed={failed}")
    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
