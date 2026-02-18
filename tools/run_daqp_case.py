#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

INF = 1e20


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate and run a DAQP C driver from a JSON problem file."
    )
    parser.add_argument("--problem", required=True, help="Problem JSON path.")
    parser.add_argument(
        "--daqp-root",
        default="/Users/mikaelj/Documents/Codex/daqp",
        help="Path to local DAQP clone/build root.",
    )
    parser.add_argument("--name", default="case", help="Case name for temp files/log headers.")
    parser.add_argument("--out-trace", default=None, help="Trace output file (stdout from DAQP).")
    parser.add_argument("--out-summary", default=None, help="Summary output file (stderr).")
    parser.add_argument(
        "--make-fixture",
        action="store_true",
        help="Also call tools/daqp_trace_adapter.py to create a fixture.",
    )
    parser.add_argument(
        "--strict-ids",
        action="store_true",
        help="When creating fixture, require exact add/remove ID matching.",
    )
    parser.add_argument("--fixture-name", default=None, help="Fixture name override.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    problem_path = Path(args.problem).resolve()
    daqp_root = Path(args.daqp_root).resolve()
    daqp_build = daqp_root / "build"
    daqp_include = daqp_root / "include"
    daqp_lib = daqp_build / "libdaqp.dylib"

    if not daqp_lib.exists():
        raise SystemExit(f"Missing DAQP library: {daqp_lib}")

    problem = json.loads(problem_path.read_text(encoding="utf-8"))
    x0_raw = problem.get("x0")
    if x0_raw is not None:
        if any(abs(float(v)) > 0 for v in x0_raw):
            print(
                "[WARN] Problem x0 is nonzero, but DAQP C run does not warm-start from x0. "
                "For strict trajectory parity, use x0=zeros in fixture problems.",
                file=sys.stderr,
            )
    data = convert_problem(problem)
    c_src = render_c_driver(data)

    out_trace = Path(args.out_trace) if args.out_trace else repo_root / "logs" / f"{args.name}_daqp.txt"
    out_summary = (
        Path(args.out_summary) if args.out_summary else repo_root / "logs" / f"{args.name}_summary.txt"
    )
    out_trace.parent.mkdir(parents=True, exist_ok=True)
    out_summary.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        c_file = td_path / f"{args.name}.c"
        exe_file = td_path / f"{args.name}.bin"
        c_file.write_text(c_src, encoding="utf-8")

        compile_cmd = [
            "cc",
            str(c_file),
            f"-I{daqp_include}",
            f"-L{daqp_build}",
            "-ldaqp",
            "-lm",
            "-o",
            str(exe_file),
        ]
        run_cmd = [str(exe_file)]
        env = dict(os.environ)
        env["DYLD_LIBRARY_PATH"] = str(daqp_build)

        subprocess.run(compile_cmd, check=True, env=env)
        with out_trace.open("w", encoding="utf-8") as tf, out_summary.open("w", encoding="utf-8") as sf:
            subprocess.run(run_cmd, check=True, stdout=tf, stderr=sf, env=env)

    print(f"Trace:   {out_trace}")
    print(f"Summary: {out_summary}")

    if args.make_fixture:
        fixture_name = args.fixture_name or args.name
        adapter_cmd = [
            "python3",
            str(repo_root / "tools" / "daqp_trace_adapter.py"),
            "--problem",
            str(problem_path),
            "--daqp-trace",
            str(out_trace),
            "--name",
            fixture_name,
        ]
        if args.strict_ids:
            adapter_cmd.extend(["--strict-ids", "--min-seq-ratio", "1.0"])
        subprocess.run(adapter_cmd, check=True, cwd=str(repo_root))


def convert_problem(problem: Dict[str, Any]) -> Dict[str, Any]:
    H = as_2d(problem["H"])
    f = as_1d(problem["f"])
    n = len(f)
    if len(H) != n or any(len(row) != n for row in H):
        raise ValueError("H must be n x n matching f.")

    A = as_2d(problem["A"]) if "A" in problem and problem["A"] is not None else []
    mg = len(A)
    if mg > 0 and any(len(row) != n for row in A):
        raise ValueError("A must have n columns.")

    if "b" in problem and problem.get("bupper") is not None:
        raise ValueError("Use either b or bupper.")

    bupper = (
        as_1d(problem["b"])
        if problem.get("b") is not None
        else (as_1d(problem["bupper"]) if problem.get("bupper") is not None else [INF] * mg)
    )
    blower = as_1d(problem["blower"]) if problem.get("blower") is not None else [-INF] * mg
    if mg > 0 and (len(bupper) != mg or len(blower) != mg):
        raise ValueError("General bounds must match rows of A.")

    has_simple = (problem.get("xlower") is not None) or (problem.get("xupper") is not None)
    transformed_rows: List[Tuple[int, int]] = []  # (daqp_constraint_id, sign) sign: +1 upper, -1 lower
    if has_simple:
        xlower = as_1d(problem["xlower"]) if problem.get("xlower") is not None else [-INF] * n
        xupper = as_1d(problem["xupper"]) if problem.get("xupper") is not None else [INF] * n
        if len(xlower) != n or len(xupper) != n:
            raise ValueError("xlower/xupper must match n.")
        ms = n
        bupper_full = xupper + bupper
        blower_full = xlower + blower
        for i in range(n):
            if xupper[i] < INF:
                transformed_rows.append((i, +1))
            if xlower[i] > -INF:
                transformed_rows.append((i, -1))
    else:
        ms = 0
        bupper_full = bupper
        blower_full = blower

    m = ms + mg
    for j in range(mg):
        cid = ms + j
        if bupper[j] < INF:
            transformed_rows.append((cid, +1))
        if blower[j] > -INF:
            transformed_rows.append((cid, -1))

    sense = [0] * m
    ws0 = problem.get("ws0")
    if ws0 is not None:
        for rid in ws0:
            k = int(rid)
            if k < 0 or k >= len(transformed_rows):
                raise ValueError(f"ws0 index out of range: {k}")
            cid, sign = transformed_rows[k]
            # DAQP bitmasks: ACTIVE=1, LOWER=2
            sense[cid] |= 1
            if sign < 0:
                sense[cid] |= 2
            else:
                sense[cid] &= ~2

    return {
        "n": n,
        "m": m,
        "ms": ms,
        "H": flatten_row_major(H),
        "f": f,
        "A": flatten_row_major(A) if mg > 0 else [0.0],
        "bupper": bupper_full,
        "blower": blower_full,
        "sense": sense,
    }


def render_c_driver(data: Dict[str, Any]) -> str:
    return f"""#include <stdio.h>
#include "api.h"

int main(void){{
    int n = {data["n"]};
    int m = {data["m"]};
    int ms = {data["ms"]};
    double H[{len(data["H"])}] = {{{fmt_list(data["H"])}}};
    double f[{len(data["f"])}] = {{{fmt_list(data["f"])}}};
    double A[{len(data["A"])}] = {{{fmt_list(data["A"])}}};
    double bupper[{len(data["bupper"])}] = {{{fmt_list(data["bupper"])}}};
    double blower[{len(data["blower"])}] = {{{fmt_list(data["blower"])}}};
    int sense[{len(data["sense"])}] = {{{",".join(str(int(x)) for x in data["sense"])}}};

    DAQPProblem qp = {{n,m,ms,H,f,A,bupper,blower,sense,0,0}};
    double x[{data["n"]}];
    double lam[{data["m"]}];
    DAQPResult res = {{0}};
    res.x = x;
    res.lam = lam;
    daqp_quadprog(&res, &qp, NULL);

    fprintf(stderr, "exitflag=%d fval=%.17g\\n", res.exitflag, res.fval);
    for(int i=0;i<n;i++) fprintf(stderr, "x[%d]=%.17g\\n", i, x[i]);
    for(int i=0;i<m;i++) fprintf(stderr, "lam[%d]=%.17g\\n", i, lam[i]);
    return 0;
}}
"""


def as_1d(x: Any) -> List[float]:
    return [float(v) for v in x]


def as_2d(x: Any) -> List[List[float]]:
    return [[float(v) for v in row] for row in x]


def flatten_row_major(A: List[List[float]]) -> List[float]:
    out: List[float] = []
    for row in A:
        out.extend(row)
    return out


def fmt_list(vals: List[float]) -> str:
    return ",".join(f"{v:.17g}" for v in vals)


if __name__ == "__main__":
    main()
