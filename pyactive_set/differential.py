from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple


@dataclass(frozen=True)
class DiffThresholds:
    objective_abs_tol: float = 1e-8
    objective_rel_tol: float = 1e-7
    x_inf_tol: float = 1e-7
    lam_inf_tol: float = 1e-6
    trace_prefix_min: int = 0
    trace_ratio_min: float = 1.0
    require_trace_len_match: bool = True


CAUSE_WEIGHTS: Mapping[str, float] = {
    "daqp_run_failed": 120.0,
    "py_solve_failed": 120.0,
    "daqp_parse_failed": 110.0,
    "daqp_trace_missing": 100.0,
    "exit_flag_mismatch": 95.0,
    "status_mismatch": 90.0,
    "x_inf_mismatch": 85.0,
    "lam_inf_mismatch": 80.0,
    "objective_mismatch": 75.0,
    "trace_length_mismatch": 65.0,
    "trace_ratio_mismatch": 60.0,
    "trace_prefix_mismatch": 55.0,
}


EXIT_RE = re.compile(r"^exitflag=(?P<flag>-?\d+)\s+fval=(?P<fval>[-+eE0-9.]+)\s*$")
X_RE = re.compile(r"^x\[(?P<idx>\d+)\]=(?P<val>[-+eE0-9.]+)\s*$")
LAM_RE = re.compile(r"^lam\[(?P<idx>\d+)\]=(?P<val>[-+eE0-9.]+)\s*$")


def parse_daqp_summary(text: str) -> Dict[str, Any]:
    exit_flag = None
    objective = None
    xs: Dict[int, float] = {}
    lams: Dict[int, float] = {}

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        m = EXIT_RE.match(line)
        if m:
            exit_flag = int(m.group("flag"))
            objective = float(m.group("fval"))
            continue
        m = X_RE.match(line)
        if m:
            xs[int(m.group("idx"))] = float(m.group("val"))
            continue
        m = LAM_RE.match(line)
        if m:
            lams[int(m.group("idx"))] = float(m.group("val"))
            continue

    if exit_flag is None or objective is None:
        raise ValueError("Could not parse DAQP summary: missing exitflag/fval.")

    return {
        "exit_flag": int(exit_flag),
        "objective": float(objective),
        "x": _to_dense_list(xs),
        "lam": _to_dense_list(lams),
    }


def compare_case(
    *,
    case_name: str,
    py_status: str,
    py_exit_flag: int,
    py_objective: float,
    py_x: Sequence[float],
    py_lam: Sequence[float],
    py_trace_cmp: Mapping[str, Any] | None,
    daqp_status: str | None,
    daqp_exit_flag: int | None,
    daqp_objective: float | None,
    daqp_x: Sequence[float] | None,
    daqp_lam: Sequence[float] | None,
    thresholds: DiffThresholds,
    allow_primal_nonunique: bool = False,
) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {
        "objective_abs_err": None,
        "objective_rel_err": None,
        "x_inf_err": None,
        "lam_inf_err": None,
        "trace_prefix_match": None,
        "trace_sequence_ratio": None,
        "trace_py_events": None,
        "trace_daqp_events": None,
    }
    causes: List[str] = []
    extra_score = 0.0

    if daqp_exit_flag is None:
        causes.append("daqp_parse_failed")
    elif int(py_exit_flag) != int(daqp_exit_flag):
        causes.append("exit_flag_mismatch")

    if daqp_status is not None and str(py_status) != str(daqp_status):
        causes.append("status_mismatch")

    both_optimal = (
        daqp_exit_flag is not None
        and int(daqp_exit_flag) in (1, 2)
        and int(py_exit_flag) in (1, 2)
    )

    if both_optimal and daqp_objective is not None and not allow_primal_nonunique:
        abs_err, rel_err = _abs_rel_err(float(py_objective), float(daqp_objective))
        metrics["objective_abs_err"] = abs_err
        metrics["objective_rel_err"] = rel_err
        if abs_err > thresholds.objective_abs_tol and rel_err > thresholds.objective_rel_tol:
            causes.append("objective_mismatch")
            extra_score += _scaled_penalty(
                max(abs_err / max(thresholds.objective_abs_tol, 1e-300), rel_err / max(thresholds.objective_rel_tol, 1e-300))
            )

    if both_optimal and daqp_x is not None and not allow_primal_nonunique:
        x_inf = inf_norm_error(py_x, daqp_x)
        metrics["x_inf_err"] = x_inf
        if x_inf > thresholds.x_inf_tol:
            causes.append("x_inf_mismatch")
            extra_score += _scaled_penalty(x_inf / max(thresholds.x_inf_tol, 1e-300))

    if both_optimal and daqp_lam is not None:
        lam_inf = inf_norm_error(py_lam, daqp_lam)
        metrics["lam_inf_err"] = lam_inf
        if lam_inf > thresholds.lam_inf_tol:
            causes.append("lam_inf_mismatch")
            extra_score += _scaled_penalty(lam_inf / max(thresholds.lam_inf_tol, 1e-300))

    if both_optimal:
        if py_trace_cmp is None:
            causes.append("daqp_trace_missing")
        else:
            prefix = int(py_trace_cmp.get("prefix_match", 0))
            ratio = float(py_trace_cmp.get("sequence_ratio", 0.0))
            py_events = int(py_trace_cmp.get("py_events", 0))
            daqp_events = int(py_trace_cmp.get("daqp_events", 0))
            metrics["trace_prefix_match"] = prefix
            metrics["trace_sequence_ratio"] = ratio
            metrics["trace_py_events"] = py_events
            metrics["trace_daqp_events"] = daqp_events

            if thresholds.trace_prefix_min > 0 and prefix < thresholds.trace_prefix_min:
                causes.append("trace_prefix_mismatch")
            if ratio < thresholds.trace_ratio_min:
                causes.append("trace_ratio_mismatch")
            if thresholds.require_trace_len_match and py_events != daqp_events:
                causes.append("trace_length_mismatch")
    elif py_trace_cmp is not None:
        prefix = int(py_trace_cmp.get("prefix_match", 0))
        metrics["trace_prefix_match"] = prefix
        metrics["trace_sequence_ratio"] = float(py_trace_cmp.get("sequence_ratio", 0.0))
        metrics["trace_py_events"] = int(py_trace_cmp.get("py_events", 0))
        metrics["trace_daqp_events"] = int(py_trace_cmp.get("daqp_events", 0))

    severity = _base_severity(causes) + extra_score
    return {
        "name": case_name,
        "py": {
            "status": py_status,
            "exit_flag": int(py_exit_flag),
            "objective": float(py_objective),
            "x": [float(v) for v in py_x],
            "lam": [float(v) for v in py_lam],
        },
        "daqp": {
            "status": daqp_status,
            "exit_flag": daqp_exit_flag,
            "objective": daqp_objective,
            "x": None if daqp_x is None else [float(v) for v in daqp_x],
            "lam": None if daqp_lam is None else [float(v) for v in daqp_lam],
        },
        "metrics": metrics,
        "causes": causes,
        "is_match": len(causes) == 0,
        "severity": severity,
    }


def rank_causes(case_rows: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    stats: Dict[str, Dict[str, Any]] = {}
    for row in case_rows:
        name = str(row["name"])
        severity = float(row.get("severity", 0.0))
        for cause in row.get("causes", []):
            item = stats.setdefault(
                cause,
                {
                    "cause": cause,
                    "count": 0,
                    "max_severity": 0.0,
                    "top_cases": [],
                },
            )
            item["count"] += 1
            item["max_severity"] = max(float(item["max_severity"]), severity)
            item["top_cases"].append({"name": name, "severity": severity})

    ranked = list(stats.values())
    for item in ranked:
        top = sorted(item["top_cases"], key=lambda r: (-r["severity"], r["name"]))[:3]
        item["top_cases"] = top
    ranked.sort(key=lambda r: (-int(r["count"]), -float(r["max_severity"]), str(r["cause"])))
    return ranked


def inf_norm_error(a: Sequence[float], b: Sequence[float]) -> float:
    n = max(len(a), len(b))
    if n == 0:
        return 0.0
    best = 0.0
    for i in range(n):
        av = float(a[i]) if i < len(a) else 0.0
        bv = float(b[i]) if i < len(b) else 0.0
        best = max(best, abs(av - bv))
    return best


def _abs_rel_err(x: float, y: float) -> Tuple[float, float]:
    abs_err = abs(x - y)
    denom = max(abs(y), 1.0)
    rel_err = abs_err / denom
    return abs_err, rel_err


def _to_dense_list(vals: Mapping[int, float]) -> List[float]:
    if not vals:
        return []
    n = max(vals.keys()) + 1
    out = [0.0] * n
    for i, v in vals.items():
        out[int(i)] = float(v)
    return out


def _base_severity(causes: Sequence[str]) -> float:
    if not causes:
        return 0.0
    return max(float(CAUSE_WEIGHTS.get(c, 50.0)) for c in causes)


def _scaled_penalty(ratio: float) -> float:
    if ratio <= 1.0:
        return 0.0
    return min(20.0, 4.0 * math.log10(max(ratio, 1.0)))
