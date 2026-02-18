# Parity and Residual Risk Summary (2026-02-18)

This note records the latest DAQP-vs-pyActiveSet cleanup/parity pass.

## Cleanup Completed

- Removed temporary DAQP debug instrumentation by restoring:
  - `/Users/mikaelj/Documents/Codex/daqp/src/auxiliary.c`
- Rebuilt DAQP:
  - `cmake --build /Users/mikaelj/Documents/Codex/daqp/build`

## Parity Assumptions

- Parity target is DAQP-equivalent logic/heuristics, not bitwise floating-point identity.
- Strict differential checks compare status/exit flag, trace metrics, dual multipliers, objective, and primal `x`.
- Degeneracy-aware mode applies when `cond(H) > 1e12`:
  - primal `x` and objective differences are allowed,
  - status/exit flag, dual behavior, and trajectory parity remain required.

## Cross-Suite Differential Matrix (Latest)

Reports:
- `logs/diff_maros_after_fixes.json`
- `logs/diff_smoke_after_fixes.json`
- `logs/diff_maros_hs118_after_trace_filter.json`
- `logs/diff_osqp_lasso_n5_after_pdcheck.json`

Results:
- `benchmarks_maros`: 16/16 matched
- `benchmarks_smoke`: 12/12 matched
- `maros_hs118` focused check: 1/1 matched
- `osqp_lasso_n5_000*` focused check: 3/3 matched

## Residual Risk

- `benchmarks_maros` and `benchmarks_smoke` are currently fully matched under the documented parity policy.
- Remaining residual risk is concentrated in `examples/daqp_*.json` cycle/warm-start edge traces, where DAQP text traces may provide less internal event detail than Python traces.
