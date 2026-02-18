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

## Cross-Suite Differential Matrix

Reports:
- `logs/differential_matrix_maros.json`
- `logs/differential_matrix_smoke.json`
- `logs/differential_matrix_sample.json`
- `logs/differential_matrix_daqp_core.json`

Results:
- `benchmarks_maros`: 15/16 matched
- `benchmarks_smoke`: 4/12 matched
- `benchmarks_sample`: 3/5 matched
- `daqp_core`: 11/15 matched

## Residual Risk

- Main remaining risk is trajectory mismatch on specific cases:
  - `maros_hs118`
  - `rand_n6_m10_0000..0003`
  - `daqp_cycle_1d_ws_switch`
  - `daqp_cycle_2d_ws_lowers`
  - `daqp_cycle_2d_ws_uppers`
  - `daqp_ws0_remove`
- A separate high-severity bucket remains in OSQP Lasso smoke cases:
  - `osqp_lasso_n5_0000..0002` show status/exit mismatches.

Interpretation:
- Core DAQP-style and Maros behavior is close, with one persistent Maros trace divergence.
- The largest parity gaps are concentrated in cycling/warm-start edge trajectories and specific Lasso smoke cases.
