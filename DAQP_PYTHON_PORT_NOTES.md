# DAQP to Python Port Notes

## Purpose
This document explains how the DAQP-style active-set algorithm is implemented in this Python project, and summarizes the key technical insights from porting the C implementation to Python/NumPy.

The goal of this port is:
- keep DAQP logic and heuristics as close as practical,
- keep code modular and readable,
- accept lower raw performance in exchange for clarity and testability.

## Problem Form
We solve convex QPs of the form:

- minimize `0.5 x^T H x + f^T x`
- subject to:
  - simple bounds `xlower <= x <= xupper`
  - general two-sided bounds `blower <= A x <= bupper`

Core API objects:
- `QPProblem` in `pyactive_set/types.py`
- `ActiveSetSolver` in `pyactive_set/solver.py`

## High-Level Architecture

### 1) Canonical transformation (`solver._validate_problem`)
Input constraints are transformed into DAQP-like row form:
- every finite upper bound becomes one transformed row,
- every finite lower bound becomes one transformed row with sign flip,
- equalities (`upper == lower` within tolerance) become immutable rows.

Key arrays preserved for traceability:
- `transformed_to_logical`
- `transformed_sign` (`+1` upper, `-1` lower)
- `logical_upper_row`, `logical_lower_row`
- `mutable` flags

Important DAQP compatibility detail:
- benchmark sentinel bounds (`>= 1e20`, `<= -1e20`) are treated as infinities.

### 2) Dual workspace (`pyactive_set/dual.py`)
Workspace holds:
- transformed primal data (`A`, `b`, metadata),
- dual system data (`G`, `d`),
- active set + multipliers (`active_set`, `lam`, `lam_star`),
- LDL helper (`LDLActiveSetSolver`).

### 3) Iteration loop (`solver._solve_core`)
DAQP-like loop:
1. compute constrained stationary point (`compute_lam_star`)
2. try remove blocking constraint (`remove_blocking`)
3. if regular mode:
   - update primal (`primal_from_dual`, unless KKT fallback branch),
   - add most infeasible constraint (`add_infeasible`)
4. apply cycle guard / repair / refactor logic
5. terminate on optimal, infeasible, cycling, or iteration limit

Trace events mirror DAQP modes/actions:
- `regular`: `add/remove/optimal/refactor/repair/cycling`
- `singular`: `remove/infeasible`

## Core Algorithm Components

### `compute_lam_star`
- Regular case: solve reduced dual system with LDL.
- Singular case with mutable active rows: compute DAQP-like singular direction.
- Singular case with immutable-only active rows: use primal KKT fallback branch (stabilizes singular equality-only starts).

### `remove_blocking`
- Implements DAQP-like ratio test:
  - regular: `alpha = -lam / (lam_star - lam)`
  - singular: `alpha = -lam / lam_star`
- removes first blocking row by minimum candidate.

### `add_infeasible`
- scans constraints in DAQP order:
  - simple logical constraints first,
  - then general logical constraints.
- checks upper before lower per logical constraint.
- uses DAQP-like scaled infeasibility scoring and tolerance handling.

### Cycle guard
- applied after successful add step,
- uses DAQP-style merit surrogate and progress tolerance behavior.

## Important Porting Insights

### 1) Constraint bookkeeping matters more than linear algebra backend
Numerical mismatch was often caused by:
- logical-vs-transformed activity mistakes,
- side/sign conventions (`upper` vs `lower`),
- add/remove scan order,
not by solve precision alone.

### 2) DAQP add decision is sensitive to scaling and tolerance interpretation
Two major parity fixes:
- DAQP-like add-candidate scaling from `diag(G)`-derived row scales,
- threshold comparison behavior aligned with DAQP decision space.

These changes moved first-trace divergence much later on hard cases (e.g. `maros_hs118`).

### 3) Singular-mode behavior is highly branch-sensitive
Parity depended on:
- when singular direction is used,
- sign handling in transformed coordinates,
- how immutable singular blocks are handled.

For immutable singular starts, a narrow primal KKT fallback stabilized behavior in difficult cases (e.g. `maros_tame`).

### 4) DAQP benchmark data uses practical infinities
`±1e20` appears frequently and should be treated as infinite bounds.
Interpreting them as finite changes the optimization problem and can force false extra active constraints.

### 5) Differential testing must account for non-unique primal solutions
In rank-deficient/ill-conditioned QPs, DAQP and Python can match:
- exit/status,
- dual behavior,
- active-set trajectory,
while still returning different primal representatives.

To avoid false negatives, differential tooling supports a degeneracy-aware mode (high `cond(H)`) that does not fail purely on primal `x`/objective differences.

## Code Map
- Solver loop: `pyactive_set/solver.py`
- Dual mechanics: `pyactive_set/dual.py`
- LDL updates: `pyactive_set/ldl.py`
- Types/options: `pyactive_set/types.py`
- Differential comparison: `pyactive_set/differential.py`
- DAQP run adapter: `tools/run_daqp_case.py`
- Batch differential runner: `tools/differential_benchmark.py`

## What Is Intentionally Not Bitwise-Equivalent
- NumPy solves are used instead of DAQP's exact in-place C arithmetic paths.
- Some DAQP edge-case exits are matched via targeted parity guards rather than a literal clone of every internal state mutation.
- Differential policy is explicit about degeneracy/non-uniqueness handling.

## Exact Parity Assumptions Used in This Repo
- We evaluate parity primarily by:
  - solver exit/status agreement,
  - active-set trajectory agreement (prefix/sequence metrics),
  - dual multiplier consistency.
- We do not require bitwise-identical primal vectors because DAQP and NumPy can take different numerically valid linear-solve paths.
- `tools/differential_benchmark.py` enables `allow_primal_nonunique=True` when `cond(H) > 1e12`.
- In that degeneracy-aware mode:
  - objective and primal `x` mismatches do not fail the case,
  - status/exit flag mismatches still fail,
  - multiplier and trace mismatches still fail.
- This policy is intended only for ill-conditioned/rank-deficient cases and should not be used to mask mismatches on well-conditioned problems.

## Practical Takeaway
For well-conditioned convex QPs, this port follows DAQP logic closely and reproduces event flow and outcomes robustly.  
For highly degenerate problems, equivalence should be judged by solver status, dual/active-set behavior, and trace consistency rather than only a single primal representative.
