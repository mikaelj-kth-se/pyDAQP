from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List


EVENT_LINE_PATTERNS = [
    re.compile(
        r"it(?:eration)?\s*=\s*(?P<iteration>-?\d+).*?"
        r"mode\s*=\s*(?P<mode>[a-zA-Z_]+).*?"
        r"action\s*=\s*(?P<action>[a-zA-Z_]+).*?"
        r"(?:n_active\s*=\s*(?P<n_active>-?\d+))?.*?"
        r"(?:add(?:ed)?(?:_constraint)?\s*=\s*(?P<added>-?\d+|None|null))?.*?"
        r"(?:rm|remove|removed)(?:_constraint)?\s*=\s*(?P<removed>-?\d+|None|null)?",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*(?P<action>add|remove|optimal|infeasible|repair|refactor|cycling)\b"
        r"(?:\s+mode=(?P<mode>[a-zA-Z_]+))?"
        r"(?:\s+add=(?P<added>-?\d+))?"
        r"(?:\s+rm=(?P<removed>-?\d+))?"
        r"(?:\s+n_active=(?P<n_active>-?\d+))?\s*$",
        re.IGNORECASE,
    ),
]


def read_daqp_trace(path: Path) -> List[Dict[str, Any]]:
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8")
    if suffix == ".json":
        data = json.loads(text)
        if isinstance(data, dict) and "trace" in data:
            return _normalize_events(data["trace"])
        if isinstance(data, dict) and "expected" in data and "trace" in data["expected"]:
            return _normalize_events(data["expected"]["trace"])
        if isinstance(data, list):
            return _normalize_events(data)
        raise ValueError("JSON trace must be a list or contain a 'trace' list.")
    if suffix == ".jsonl":
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        return _normalize_events(rows)
    return _parse_text_trace(text)


def build_fixture_payload(
    name: str,
    problem_data: Dict[str, Any],
    trace_events: List[Dict[str, Any]],
    status: str = "optimal",
    exit_flag: int = 1,
    min_prefix_match: int | None = None,
    min_sequence_ratio: float = 0.9,
    ignore_ids: bool = True,
) -> Dict[str, Any]:
    if min_prefix_match is None:
        min_prefix_match = max(1, min(3, len(trace_events)))
    return {
        "name": name,
        "problem": problem_data,
        "x0": problem_data.get("x0"),
        "ws0": problem_data.get("ws0"),
        "expected": {
            "status": status,
            "exit_flag": exit_flag,
            "min_prefix_match": int(min_prefix_match),
            "min_sequence_ratio": float(min_sequence_ratio),
            "ignore_ids": bool(ignore_ids),
            "trace": trace_events,
        },
    }


def _normalize_events(events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for e in events:
        out.append(
            {
                "action": str(e.get("action", "")).lower(),
                "mode": str(e.get("mode", "regular")).lower(),
                "added_constraint": _to_int(e.get("added_constraint", e.get("add_id", e.get("add")))),
                "removed_constraint": _to_int(
                    e.get("removed_constraint", e.get("remove_id", e.get("rm")))
                ),
                "n_active": _to_int(e.get("n_active")),
            }
        )
    return out


def _parse_text_trace(text: str) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        # First try key=value token parsing (most robust for debug logs).
        toks = {}
        for tok in s.replace(",", " ").split():
            if "=" not in tok:
                continue
            k, v = tok.split("=", 1)
            toks[k.strip().lower()] = v.strip()
        action = toks.get("action")
        if action:
            events.append(
                {
                    "action": action.lower(),
                    "mode": toks.get("mode", "regular").lower(),
                    "added_constraint": _to_int(
                        toks.get("added_constraint", toks.get("add", toks.get("add_id")))
                    ),
                    "removed_constraint": _to_int(
                        toks.get(
                            "removed_constraint",
                            toks.get("rm", toks.get("remove", toks.get("remove_id"))),
                        )
                    ),
                    "n_active": _to_int(toks.get("n_active")),
                }
            )
            continue

        parsed = None
        for pat in EVENT_LINE_PATTERNS:
            m = pat.search(s)
            if m is None:
                continue
            gd = m.groupdict()
            parsed = {
                "action": str(gd.get("action", "")).lower(),
                "mode": str(gd.get("mode") or "regular").lower(),
                "added_constraint": _to_int(gd.get("added")),
                "removed_constraint": _to_int(gd.get("removed")),
                "n_active": _to_int(gd.get("n_active")),
            }
            break
        if parsed is not None and parsed["action"]:
            events.append(parsed)
    if not events:
        raise ValueError("No trace events detected in text input.")
    return events


def _to_int(v: Any) -> int | None:
    if v is None:
        return None
    s = str(v).strip().lower()
    if s in {"", "none", "null", "nan"}:
        return None
    return int(s)
