#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pyactive_set.benchmarks import (  # noqa: E402
    BenchmarkCase,
    generate_hpipm_mpc_cases,
    generate_osqp_lasso_cases,
    generate_random_convex_cases,
    iter_maros_mat_cases,
    write_cases,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate benchmark QP JSON corpus for DAQP-vs-pyActiveSet differential testing."
    )
    parser.add_argument("--out-dir", default="examples/benchmarks")
    parser.add_argument("--clean", action="store_true", help="Remove output directory before writing.")
    parser.add_argument("--seed", type=int, default=1)

    parser.add_argument("--random-count", type=int, default=20)
    parser.add_argument("--random-n", type=int, default=8)
    parser.add_argument("--random-m", type=int, default=16)

    parser.add_argument("--osqp-lasso-count", type=int, default=10)
    parser.add_argument("--osqp-lasso-n", type=int, default=8)
    parser.add_argument("--osqp-lasso-m-factor", type=int, default=6)

    parser.add_argument("--hpipm-mpc-count", type=int, default=10)
    parser.add_argument("--hpipm-nx", type=int, default=4)
    parser.add_argument("--hpipm-nu", type=int, default=2)
    parser.add_argument("--hpipm-horizon", type=int, default=4)

    parser.add_argument(
        "--maros-dir",
        default=None,
        help="Path to Maros .mat directory (e.g. osqp_benchmarks/problem_classes/maros_meszaros_data).",
    )
    parser.add_argument("--maros-max-cases", type=int, default=20)
    parser.add_argument("--maros-max-n", type=int, default=40)
    parser.add_argument("--maros-max-m", type=int, default=200)

    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    if args.clean and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cases: List[BenchmarkCase] = []
    cases.extend(
        generate_random_convex_cases(
            count=args.random_count,
            n=args.random_n,
            m=args.random_m,
            seed=args.seed,
        )
    )
    cases.extend(
        generate_osqp_lasso_cases(
            count=args.osqp_lasso_count,
            n_features=args.osqp_lasso_n,
            m_factor=args.osqp_lasso_m_factor,
            seed=args.seed + 101,
        )
    )
    cases.extend(
        generate_hpipm_mpc_cases(
            count=args.hpipm_mpc_count,
            nx=args.hpipm_nx,
            nu=args.hpipm_nu,
            horizon=args.hpipm_horizon,
            seed=args.seed + 202,
        )
    )

    maros_added = 0
    maros_skipped_reason = None
    if args.maros_dir:
        maros_dir = Path(args.maros_dir)
        if not maros_dir.exists():
            maros_skipped_reason = f"missing path: {maros_dir}"
        else:
            try:
                maros_cases = iter_maros_mat_cases(
                    root=maros_dir,
                    max_cases=args.maros_max_cases,
                    max_n=args.maros_max_n,
                    max_m=args.maros_max_m,
                )
                maros_added = len(maros_cases)
                cases.extend(maros_cases)
            except Exception as exc:
                maros_skipped_reason = str(exc)

    written = write_cases(cases, out_dir)
    print(f"Wrote {len(written)} cases to {out_dir}")
    print(
        f"Counts: random={args.random_count} osqp_lasso={args.osqp_lasso_count} "
        f"hpipm_mpc={args.hpipm_mpc_count} maros={maros_added}"
    )
    if maros_skipped_reason:
        print(f"[WARN] Maros import skipped: {maros_skipped_reason}")


if __name__ == "__main__":
    main()
