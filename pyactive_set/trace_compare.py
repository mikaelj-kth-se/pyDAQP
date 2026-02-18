from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .types import IterationTrace


@dataclass(frozen=True)
class NormalizedEvent:
    action: str
    mode: str
    added: Optional[int]
    removed: Optional[int]
    n_active: Optional[int]


def normalize_event_dict(event: Dict[str, Any]) -> NormalizedEvent:
    return NormalizedEvent(
        action=str(event.get("action", "")),
        mode=str(event.get("mode", "regular")),
        added=_maybe_int(event.get("added_constraint", event.get("add_id"))),
        removed=_maybe_int(event.get("removed_constraint", event.get("remove_id"))),
        n_active=_maybe_int(event.get("n_active")),
    )


def normalize_iteration_trace(trace: Sequence[IterationTrace]) -> List[NormalizedEvent]:
    out: List[NormalizedEvent] = []
    for ev in trace:
        out.append(
            NormalizedEvent(
                action=ev.action,
                mode=ev.mode,
                added=ev.added_constraint,
                removed=ev.removed_constraint,
                n_active=ev.n_active,
            )
        )
    return out


def normalize_generic_trace(events: Iterable[Dict[str, Any]]) -> List[NormalizedEvent]:
    return [normalize_event_dict(ev) for ev in events]


def align_observable_traces(
    py_trace: Sequence[NormalizedEvent], daqp_trace: Sequence[NormalizedEvent]
) -> Tuple[List[NormalizedEvent], List[NormalizedEvent]]:
    """
    Align traces to DAQP-observable events.

    DAQP text traces may omit remove events; in that case, compare against
    the Python sub-trace without remove actions.
    """
    py_out = list(py_trace)
    daqp_out = list(daqp_trace)
    if daqp_out and not any(ev.action == "remove" for ev in daqp_out):
        py_out = [ev for ev in py_out if ev.action != "remove"]
    return py_out, daqp_out


def compare_normalized_traces(
    py_trace: Sequence[NormalizedEvent], daqp_trace: Sequence[NormalizedEvent]
) -> Dict[str, Any]:
    py_seq = [_event_key(ev) for ev in py_trace]
    daqp_seq = [_event_key(ev) for ev in daqp_trace]

    min_len = min(len(py_seq), len(daqp_seq))
    prefix_match = 0
    indexed_match = 0
    mismatches: List[Dict[str, Any]] = []

    for i in range(min_len):
        same = py_seq[i] == daqp_seq[i]
        if same and prefix_match == i:
            prefix_match += 1
        if same:
            indexed_match += 1
        elif len(mismatches) < 10:
            mismatches.append(
                {
                    "index": i,
                    "py": _event_to_dict(py_trace[i]),
                    "daqp": _event_to_dict(daqp_trace[i]),
                }
            )

    matcher = SequenceMatcher(a=py_seq, b=daqp_seq, autojunk=False)
    ratio = matcher.ratio()

    return {
        "py_events": len(py_seq),
        "daqp_events": len(daqp_seq),
        "prefix_match": prefix_match,
        "indexed_match": indexed_match,
        "sequence_ratio": ratio,
        "mismatches": mismatches,
    }


def _event_key(ev: NormalizedEvent) -> Tuple[Any, ...]:
    return (ev.action, ev.mode, ev.added, ev.removed, ev.n_active)


def _event_to_dict(ev: NormalizedEvent) -> Dict[str, Any]:
    return {
        "action": ev.action,
        "mode": ev.mode,
        "added": ev.added,
        "removed": ev.removed,
        "n_active": ev.n_active,
    }


def _maybe_int(x: Any) -> Optional[int]:
    if x is None:
        return None
    try:
        return int(x)
    except (TypeError, ValueError):
        return None
