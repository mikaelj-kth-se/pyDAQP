# pyActiveSet

Clean, minimal active-set implementation for convex QPs, inspired by DAQP logic.

## Scope (first version)

- Problem forms:
  - `min 0.5 x^T H x + f^T x`
  - simple bounds: `xlower <= x <= xupper`
  - general two-sided constraints: `blower <= A x <= bupper`
  - backward-compatible shorthand: `A x <= b`
- DAQP-like dual active-set loop with:
  - explicit dual iterates (`lam`, `lam_star`)
  - blocking-removal interpolation (`alpha` step in multipliers)
  - singular-basis direction step with blocking removal
  - infeasibility-driven constraint activation
  - progress/cycle guard with active-set repair
- Pluggable linear algebra backend (default: dense NumPy)
- Modular layout:
  - `pyactive_set/dual.py`: dual workspace + DAQP-like heuristics
  - `pyactive_set/ldl.py`: compact LDL' working-set factorization logic
  - `pyactive_set/solver.py`: thin orchestration layer

## Quick start

```python
import numpy as np
from pyactive_set import ActiveSetSolver, QPProblem

H = np.eye(2)
f = np.zeros(2)
A = np.array([[1.0, 1.0]])

solver = ActiveSetSolver()
result = solver.solve(
    QPProblem(H=H, f=f, A=A, blower=np.array([-1.0]), bupper=np.array([2.0])),
    x0=np.array([0.0, 0.0]),
)
print(result.x, result.status)
```

## Notes

- `x0` is optional and may be infeasible by default (`require_feasible_start=False`).
- `ws0` can be provided to seed the active set (DAQP-style warm start).
- Set `enable_trace=True` in `SolverOptions` to capture iteration events for trajectory comparison.
- Set `eps_prox > 0` to enable a proximal outer loop (`eta_prox`, `prox_max_iter`).
- `SolveResult` includes DAQP-style `exit_flag` integers (e.g. `1` optimal, `-4` iterlimit).
- This is a reference implementation focused on algorithm clarity, not performance.
- Porting details and algorithm notes: `DAQP_PYTHON_PORT_NOTES.md`.

## Parity Assumptions

- Parity target is DAQP-equivalent active-set logic and heuristics, not bitwise-identical floating-point arithmetic.
- Solver behavior matches DAQP's strict convexity requirement: if `H + eps_prox I` is not positive definite, status is `nonconvex` (`exit_flag=-5`).
- Differential comparisons are strict by default (`exit_flag`, objective, `x`, multipliers, and trace metrics).
- Degeneracy-aware mode is enabled per case when `cond(H) > 1e12` in `tools/differential_benchmark.py`.
- In degeneracy-aware mode, primal representative mismatches (`x` and objective) are allowed; status, dual behavior, and trajectory parity remain required.
- DAQP text traces often omit remove events; differential benchmarking compares against the DAQP-observable Python sub-trace in that case.
- Latest matrix run and residual-risk notes: `PARITY_RISK_SUMMARY.md`.

## Trajectory Comparison

Run pyActiveSet and compare against a DAQP trace:

```bash
python3 tools/trace_compare.py --problem examples/trace_problem.json --print-events
```

If you have a DAQP trace JSON (either `{"trace":[...]}` or `[...]`), compare directly:

```bash
python3 tools/trace_compare.py \
  --problem examples/trace_problem.json \
  --daqp-trace /path/to/daqp_trace.json \
  --out /tmp/trace_compare_report.json
```

Fixture-based conformance tests live in `tests/fixtures/trace_cases/`.

Convert DAQP traces into fixture files:

```bash
python3 tools/daqp_trace_adapter.py \
  --problem examples/trace_problem.json \
  --daqp-trace /path/to/daqp_trace.txt \
  --name my_case
```

For exact add/remove ID conformance:

```bash
python3 tools/daqp_trace_adapter.py \
  --problem examples/trace_problem.json \
  --daqp-trace /path/to/daqp_trace.txt \
  --name my_case \
  --strict-ids
```

Accepted trace formats:
- `.json`: list of events or `{ "trace": [...] }`
- `.jsonl`: one event JSON per line
- text: lines like `it=1 mode=regular action=add n_active=1 add=0 rm=None`

One-command path (generate DAQP trace + fixture from a problem JSON):

```bash
python3 tools/run_daqp_case.py \
  --problem examples/my_case.json \
  --name my_case_auto \
  --make-fixture \
  --strict-ids
```

Note: with `--strict-ids`, `tools/run_daqp_case.py` also sets `--min-seq-ratio 1.0` for fixture creation.
Note: DAQP C runs here do not use `x0` warm-start; for strict trajectory parity, use `x0` as zeros.
Note: `run_daqp_case.py` supports `ws0` in problem JSON (transformed-row IDs) and maps it to DAQP warm-start `sense` bits.
If older DAQP logs omit add/remove IDs, strict mode automatically falls back to `ignore_ids=true` with a warning.

Batch conversion over many cases:

```bash
python3 tools/run_daqp_batch.py \
  --pattern "examples/*.json" \
  --make-fixture \
  --strict-ids \
  --continue-on-error
```

## Differential Benchmark

Run strict DAQP-vs-Python numerical and trajectory comparison over a corpus:

```bash
python3 tools/differential_benchmark.py \
  --pattern "examples/daqp_*.json" \
  --out logs/differential_report.json
```

The report includes:
- per-case deltas (`x`, multipliers, objective, exit flag, trace metrics),
- mismatch causes for each case,
- ranked mismatch causes across the full corpus (count + worst severity + examples).

Tune strictness with:
- `--objective-abs-tol`, `--objective-rel-tol`
- `--x-inf-tol`, `--lam-inf-tol`
- `--trace-prefix-min`, `--trace-ratio-min`
- `--allow-trace-len-mismatch`

## Comprehensive Suite Generation

Generate a mixed benchmark corpus (random + OSQP-style Lasso + HPIPM-style MPC + optional Maros `.mat` import):

```bash
python3 tools/generate_benchmark_cases.py \
  --out-dir examples/benchmarks \
  --clean \
  --seed 7 \
  --random-count 50 \
  --osqp-lasso-count 30 \
  --hpipm-mpc-count 30 \
  --maros-dir /path/to/maros_meszaros_data \
  --maros-max-cases 50 \
  --maros-max-n 40 \
  --maros-max-m 200
```

Then run differential comparison on the generated corpus:

```bash
python3 tools/differential_benchmark.py \
  --pattern "examples/benchmarks/*.json" \
  --out logs/differential_benchmarks.json \
  --continue-on-error
```

Repository notes:
- OSQP benchmark repo: `https://github.com/osqp/osqp_benchmarks`
- HPIPM repo: `https://github.com/giaf/hpipm`
- Maros `.mat` data is available in `osqp_benchmarks/problem_classes/maros_meszaros_data/` and can be imported directly.
