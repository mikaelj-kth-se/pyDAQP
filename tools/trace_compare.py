#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pyactive_set import ActiveSetSolver, QPProblem, SolverOptions
from pyactive_set.trace_compare import (
    compare_normalized_traces,
    normalize_generic_trace,
    normalize_iteration_trace,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run pyActiveSet with tracing and compare against DAQP trace."
    )
    parser.add_argument("--problem", required=True, help="Path to JSON problem file.")
    parser.add_argument("--daqp-trace", help="Path to DAQP trace JSON file.")
    parser.add_argument("--out", help="Optional output JSON path.")
    parser.add_argument("--print-events", action="store_true", help="Print py trace events.")
    args = parser.parse_args()

    data = _load_json(Path(args.problem))
    problem, x0, ws0, options = _parse_problem_file(data)
    options.enable_trace = True

    result = ActiveSetSolver(options=options).solve(problem, x0=x0, ws0=ws0)
    py_norm = normalize_iteration_trace(result.trace)

    payload: Dict[str, Any] = {
        "status": result.status,
        "exit_flag": result.exit_flag,
        "iterations": result.iterations,
        "objective": result.objective,
        "x": result.x.tolist(),
        "active_set": list(result.active_set),
        "multipliers": result.multipliers.tolist(),
        "trace": [ev.__dict__ for ev in result.trace],
    }

    if args.print_events:
        for ev in result.trace:
            print(
                f"it={ev.iteration:4d} mode={ev.mode:8s} action={ev.action:10s} "
                f"n_active={ev.n_active:3d} add={ev.added_constraint} rm={ev.removed_constraint} "
                f"alpha={ev.alpha}"
            )

    if args.daqp_trace:
        daqp_data = _load_json(Path(args.daqp_trace))
        daqp_events = daqp_data["trace"] if isinstance(daqp_data, dict) else daqp_data
        daqp_norm = normalize_generic_trace(daqp_events)
        payload["comparison"] = compare_normalized_traces(py_norm, daqp_norm)

    if args.out:
        Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    else:
        print(json.dumps(payload, indent=2))


def _parse_problem_file(
    data: Dict[str, Any]
) -> tuple[QPProblem, Optional[np.ndarray], Optional[list[int]], SolverOptions]:
    H = np.array(data["H"], dtype=float)
    f = np.array(data["f"], dtype=float)

    kwargs: Dict[str, Any] = {}
    for key in ("A", "b", "blower", "bupper", "xlower", "xupper"):
        if key in data and data[key] is not None:
            kwargs[key] = np.array(data[key], dtype=float)

    problem = QPProblem(H=H, f=f, **kwargs)
    x0 = np.array(data["x0"], dtype=float) if "x0" in data and data["x0"] is not None else None
    ws0 = [int(v) for v in data.get("ws0", [])] if "ws0" in data else None
    options = SolverOptions(**data.get("options", {}))
    return problem, x0, ws0, options


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
