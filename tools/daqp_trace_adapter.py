#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pyactive_set.daqp_trace_adapter import build_fixture_payload, read_daqp_trace


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert DAQP logs/traces into pyActiveSet conformance fixtures."
    )
    parser.add_argument("--problem", required=True, help="Problem JSON path (same schema as trace_compare).")
    parser.add_argument("--daqp-trace", required=True, help="DAQP trace input (.json/.jsonl/.txt).")
    parser.add_argument("--name", required=True, help="Fixture name.")
    parser.add_argument(
        "--out",
        default=None,
        help="Output fixture path (default: tests/fixtures/trace_cases/<name>.json).",
    )
    parser.add_argument("--status", default="optimal", help="Expected solver status.")
    parser.add_argument("--exit-flag", type=int, default=1, help="Expected DAQP-style exit flag.")
    parser.add_argument(
        "--min-seq-ratio",
        type=float,
        default=0.9,
        help="Minimum sequence similarity threshold for conformance test.",
    )
    parser.add_argument(
        "--min-prefix",
        type=int,
        default=None,
        help="Minimum matching prefix length (default: auto from trace length).",
    )
    parser.add_argument(
        "--strict-ids",
        action="store_true",
        help="Require add/remove IDs to match in conformance fixtures.",
    )
    args = parser.parse_args()

    problem_data = _load_json(Path(args.problem))
    trace_events = read_daqp_trace(Path(args.daqp_trace))
    strict_ids = args.strict_ids
    if strict_ids:
        missing = []
        for i, ev in enumerate(trace_events):
            action = str(ev.get("action", "")).lower()
            if action == "add" and ev.get("added_constraint") is None:
                missing.append((i, "add"))
            if action == "remove" and ev.get("removed_constraint") is None:
                missing.append((i, "remove"))
        if missing:
            print(
                "[WARN] strict IDs requested, but DAQP trace has missing add/remove IDs; "
                "falling back to ignore_ids=true for this fixture.",
                file=sys.stderr,
            )
            strict_ids = False
    fixture = build_fixture_payload(
        name=args.name,
        problem_data=problem_data,
        trace_events=trace_events,
        status=args.status,
        exit_flag=args.exit_flag,
        min_prefix_match=args.min_prefix,
        min_sequence_ratio=args.min_seq_ratio,
        ignore_ids=not strict_ids,
    )

    out = Path(args.out) if args.out else Path("tests/fixtures/trace_cases") / f"{args.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(fixture, indent=2), encoding="utf-8")
    print(f"Wrote fixture: {out}")
    print(f"Events: {len(trace_events)}")


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
