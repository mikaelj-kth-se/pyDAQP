#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pyactive_set import ActiveSetSolver, QPProblem, SolverOptions
from pyactive_set.daqp_trace_adapter import read_daqp_trace
from pyactive_set.differential import DiffThresholds, compare_case, parse_daqp_summary, rank_causes
from pyactive_set.status import exit_to_status
from pyactive_set.trace_compare import (
    align_observable_traces,
    compare_normalized_traces,
    normalize_generic_trace,
    normalize_iteration_trace,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Strict DAQP-vs-pyActiveSet differential benchmark and mismatch ranking."
    )
    parser.add_argument(
        "--pattern",
        default="examples/daqp_*.json",
        help="Glob pattern for problem JSON files.",
    )
    parser.add_argument(
        "--daqp-root",
        default="/Users/mikaelj/Documents/Codex/daqp",
        help="Path to local DAQP clone/build root.",
    )
    parser.add_argument(
        "--logs-dir",
        default="logs/differential",
        help="Directory for DAQP trace/summary logs.",
    )
    parser.add_argument(
        "--out",
        default="logs/differential_report.json",
        help="Output JSON report path.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Keep processing remaining cases after DAQP run failures.",
    )
    parser.add_argument("--objective-abs-tol", type=float, default=1e-8)
    parser.add_argument("--objective-rel-tol", type=float, default=1e-7)
    parser.add_argument("--x-inf-tol", type=float, default=1e-7)
    parser.add_argument("--lam-inf-tol", type=float, default=1e-6)
    parser.add_argument("--trace-prefix-min", type=int, default=0)
    parser.add_argument("--trace-ratio-min", type=float, default=1.0)
    parser.add_argument("--allow-trace-len-mismatch", action="store_true")
    args = parser.parse_args()

    thresholds = DiffThresholds(
        objective_abs_tol=args.objective_abs_tol,
        objective_rel_tol=args.objective_rel_tol,
        x_inf_tol=args.x_inf_tol,
        lam_inf_tol=args.lam_inf_tol,
        trace_prefix_min=args.trace_prefix_min,
        trace_ratio_min=args.trace_ratio_min,
        require_trace_len_match=not args.allow_trace_len_mismatch,
    )

    problems = sorted(REPO_ROOT.glob(args.pattern))
    if not problems:
        raise SystemExit(f"No files matched pattern: {args.pattern}")

    logs_dir = Path(args.logs_dir)
    if not logs_dir.is_absolute():
        logs_dir = REPO_ROOT / logs_dir
    logs_dir.mkdir(parents=True, exist_ok=True)

    case_rows: List[Dict[str, Any]] = []
    for problem_path in problems:
        case_name = case_id_for_path(problem_path)
        trace_path = logs_dir / f"{case_name}_daqp.txt"
        summary_path = logs_dir / f"{case_name}_summary.txt"

        daqp_ok, daqp_err = run_daqp_case(
            problem_path=problem_path,
            case_name=case_name,
            trace_path=trace_path,
            summary_path=summary_path,
            daqp_root=args.daqp_root,
        )
        if not daqp_ok:
            row = {
                "name": case_name,
                "problem": str(problem_path),
                "causes": ["daqp_run_failed"],
                "is_match": False,
                "severity": 120.0,
                "error": daqp_err,
            }
            case_rows.append(row)
            print(f"[ERR] {case_name}: DAQP run failed")
            if not args.continue_on_error:
                break
            continue

        try:
            py_result = run_python_case(problem_path)
        except Exception as exc:  # pragma: no cover - defensive path
            row = {
                "name": case_name,
                "problem": str(problem_path),
                "causes": ["py_solve_failed"],
                "is_match": False,
                "severity": 120.0,
                "error": str(exc),
            }
            case_rows.append(row)
            print(f"[ERR] {case_name}: Python solve failed")
            if not args.continue_on_error:
                break
            continue
        # Degenerate/near-singular Hessians can yield non-unique primal x while
        # preserving equivalent dual/trace behavior.
        case_data = json.loads(problem_path.read_text(encoding="utf-8"))
        H_case = np.array(case_data["H"], dtype=float)
        allow_primal_nonunique = False
        try:
            cond_h = float(np.linalg.cond(H_case))
            if cond_h > 1e12:
                allow_primal_nonunique = True
        except Exception:
            allow_primal_nonunique = False

        daqp_status = None
        daqp_summary: Dict[str, Any] = {}
        parse_error = None
        try:
            daqp_summary = parse_daqp_summary(summary_path.read_text(encoding="utf-8"))
            daqp_status = exit_to_status(int(daqp_summary["exit_flag"]))
        except Exception as exc:
            parse_error = str(exc)

        trace_cmp = None
        try:
            daqp_events = read_daqp_trace(trace_path)
            py_norm = normalize_iteration_trace(py_result["result"].trace)
            daqp_norm = normalize_generic_trace(daqp_events)
            py_norm, daqp_norm = align_observable_traces(py_norm, daqp_norm)
            trace_cmp = compare_normalized_traces(
                py_norm,
                daqp_norm,
            )
        except Exception:
            trace_cmp = None

        row = compare_case(
            case_name=case_name,
            py_status=py_result["result"].status,
            py_exit_flag=py_result["result"].exit_flag,
            py_objective=py_result["result"].objective,
            py_x=py_result["result"].x.tolist(),
            py_lam=py_result["result"].multipliers.tolist(),
            py_trace_cmp=trace_cmp,
            daqp_status=daqp_status,
            daqp_exit_flag=daqp_summary.get("exit_flag"),
            daqp_objective=daqp_summary.get("objective"),
            daqp_x=daqp_summary.get("x"),
            daqp_lam=daqp_summary.get("lam"),
            thresholds=thresholds,
            allow_primal_nonunique=allow_primal_nonunique,
        )
        row["problem"] = str(problem_path)
        if parse_error is not None:
            row.setdefault("warnings", []).append(parse_error)

        case_rows.append(row)
        tag = "OK " if row["is_match"] else "MIS"
        print(f"[{tag}] {case_name} causes={','.join(row['causes']) if row['causes'] else '-'}")

    ranked = rank_causes(case_rows)
    total = len(case_rows)
    matched = sum(1 for r in case_rows if bool(r.get("is_match")))
    mismatched = total - matched
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "pattern": args.pattern,
        "daqp_root": args.daqp_root,
        "thresholds": thresholds.__dict__,
        "summary": {
            "total_cases": total,
            "matched_cases": matched,
            "mismatched_cases": mismatched,
        },
        "ranked_causes": ranked,
        "cases": case_rows,
    }

    out = Path(args.out)
    if not out.is_absolute():
        out = REPO_ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("")
    print(f"Report: {out}")
    print(f"Cases: total={total} matched={matched} mismatched={mismatched}")
    if ranked:
        print("Top mismatch causes:")
        for r in ranked[:8]:
            examples = ", ".join(c["name"] for c in r.get("top_cases", []))
            print(
                f"  - {r['cause']}: count={r['count']} max_severity={r['max_severity']:.2f} "
                f"examples=[{examples}]"
            )
    else:
        print("No mismatches detected.")


def run_daqp_case(
    *,
    problem_path: Path,
    case_name: str,
    trace_path: Path,
    summary_path: Path,
    daqp_root: str,
) -> Tuple[bool, str]:
    cmd = [
        "python3",
        str(REPO_ROOT / "tools" / "run_daqp_case.py"),
        "--problem",
        str(problem_path),
        "--name",
        case_name,
        "--daqp-root",
        daqp_root,
        "--out-trace",
        str(trace_path),
        "--out-summary",
        str(summary_path),
    ]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout).strip() or f"exit={proc.returncode}"
        return False, msg
    return True, ""


def run_python_case(problem_path: Path) -> Dict[str, Any]:
    data = json.loads(problem_path.read_text(encoding="utf-8"))
    problem, x0, ws0, options = parse_problem_file(data)
    options.enable_trace = True
    result = ActiveSetSolver(options=options).solve(problem, x0=x0, ws0=ws0)
    return {"result": result}


def case_id_for_path(problem_path: Path) -> str:
    rel = problem_path.resolve().relative_to(REPO_ROOT.resolve())
    stemmed = rel.with_suffix("")
    return "__".join(stemmed.parts)


def parse_problem_file(
    data: Dict[str, Any]
) -> Tuple[QPProblem, Optional[np.ndarray], Optional[List[int]], SolverOptions]:
    H = np.array(data["H"], dtype=float)
    f = np.array(data["f"], dtype=float)
    kwargs: Dict[str, Any] = {}
    for key in ("A", "b", "blower", "bupper", "xlower", "xupper"):
        if key in data and data[key] is not None:
            kwargs[key] = np.array(data[key], dtype=float)
    qp = QPProblem(H=H, f=f, **kwargs)
    x0 = np.array(data["x0"], dtype=float) if "x0" in data and data["x0"] is not None else None
    ws0_raw = data.get("ws0")
    ws0 = [int(v) for v in ws0_raw] if ws0_raw is not None else None
    opts = SolverOptions(**data.get("options", {}))
    return qp, x0, ws0, opts


if __name__ == "__main__":
    main()
