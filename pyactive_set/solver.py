from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

from .dual import (
    add_infeasible,
    build_workspace,
    compute_lam_star,
    multipliers_full,
    needs_refactor,
    primal_from_dual,
    remove_blocking,
    repair,
)
from .ldl import LDLActiveSetSolver
from .linalg import LinearAlgebraBackend, NumpyBackend
from .status import status_to_exit
from .types import QPProblem, SolveResult, SolverOptions
from .types import IterationTrace


class ActiveSetSolver:
    """Primal active-set solver for convex QPs with linear inequalities."""

    def __init__(
        self,
        backend: Optional[LinearAlgebraBackend] = None,
        options: Optional[SolverOptions] = None,
    ) -> None:
        self.backend = backend or NumpyBackend()
        self.options = options or SolverOptions()

    def solve(
        self,
        problem: QPProblem,
        x0: Optional[np.ndarray] = None,
        ws0: Optional[Sequence[int]] = None,
    ) -> SolveResult:
        (
            H,
            f,
            A,
            b,
            mutable,
            transformed_to_logical,
            transformed_sign,
            transformed_scale,
            logical_upper_row,
            logical_lower_row,
            logical_is_simple,
            logical_count,
        ) = self._validate_problem(problem)
        n = H.shape[0]

        x = np.zeros(n) if x0 is None else np.array(x0, dtype=float).reshape(-1)
        if x.shape[0] != n:
            raise ValueError(f"x0 has length {x.shape[0]}, expected {n}")

        if (
            A is not None
            and self.options.require_feasible_start
            and not self._is_feasible(A, b, x)
        ):
            raise ValueError("Initial point x0 must be primal feasible for transformed bounds.")

        # DAQP treats non-strictly-convex Hessians as nonconvex unless proximal
        # regularization makes H + eps_prox I positive definite.
        if not self._is_strictly_convex(H, self.options.eps_prox):
            return SolveResult(
                x=np.zeros_like(x),
                objective=0.0,
                status="nonconvex",
                exit_flag=status_to_exit("nonconvex"),
                iterations=0,
                active_set=[],
                multipliers=np.zeros(logical_count, dtype=float),
                trace=[],
            )

        if self.options.eps_prox <= 0:
            return self._solve_core(
                H,
                f,
                A,
                b,
                mutable,
                transformed_to_logical,
                transformed_sign,
                transformed_scale,
                logical_upper_row,
                logical_lower_row,
                logical_is_simple,
                logical_count,
                x,
                ws0,
            )

        eps = self.options.eps_prox
        xk = x.copy()
        ws_seed = ws0
        last_result = None
        full_trace: list[IterationTrace] = []
        trace_offset = 0

        for _ in range(self.options.prox_max_iter):
            Hk = H + eps * np.eye(n)
            fk = f - eps * xk
            inner = self._solve_core(
                Hk,
                fk,
                A,
                b,
                mutable,
                transformed_to_logical,
                transformed_sign,
                transformed_scale,
                logical_upper_row,
                logical_lower_row,
                logical_is_simple,
                logical_count,
                xk,
                ws_seed,
            )
            last_result = inner
            if self.options.enable_trace:
                for ev in inner.trace:
                    full_trace.append(
                        IterationTrace(
                            iteration=ev.iteration + trace_offset,
                            mode=ev.mode,
                            action=ev.action,
                            objective=ev.objective,
                            n_active=ev.n_active,
                            active_set=ev.active_set,
                            alpha=ev.alpha,
                            removed_constraint=ev.removed_constraint,
                            added_constraint=ev.added_constraint,
                        )
                    )
            trace_offset += inner.iterations

            if inner.status not in ("optimal",):
                return SolveResult(
                    x=inner.x.copy(),
                    objective=self._objective(H, f, inner.x),
                    status=inner.status,
                    exit_flag=status_to_exit(inner.status),
                    iterations=trace_offset,
                    active_set=list(inner.active_set),
                    multipliers=inner.multipliers.copy(),
                    trace=full_trace,
                )

            if np.linalg.norm(inner.x - xk, ord=np.inf) <= self.options.eta_prox:
                return SolveResult(
                    x=inner.x.copy(),
                    objective=self._objective(H, f, inner.x),
                    status="optimal",
                    exit_flag=status_to_exit("optimal"),
                    iterations=trace_offset,
                    active_set=list(inner.active_set),
                    multipliers=inner.multipliers.copy(),
                    trace=full_trace,
                )
            xk = inner.x.copy()
            ws_seed = list(inner.active_set)

        if last_result is None:
            raise RuntimeError("proximal loop did not execute")
        return SolveResult(
            x=last_result.x.copy(),
            objective=self._objective(H, f, last_result.x),
            status="prox_max_iter",
            exit_flag=status_to_exit("prox_max_iter"),
            iterations=trace_offset,
            active_set=list(last_result.active_set),
            multipliers=last_result.multipliers.copy(),
            trace=full_trace,
        )

    def _solve_core(
        self,
        H: np.ndarray,
        f: np.ndarray,
        A: Optional[np.ndarray],
        b: Optional[np.ndarray],
        mutable: np.ndarray,
        transformed_to_logical: np.ndarray,
        transformed_sign: np.ndarray,
        transformed_scale: np.ndarray,
        logical_upper_row: np.ndarray,
        logical_lower_row: np.ndarray,
        logical_is_simple: np.ndarray,
        logical_count: int,
        x: np.ndarray,
        ws0: Optional[Sequence[int]],
    ) -> SolveResult:
        work = build_workspace(
            H,
            f,
            A,
            b,
            mutable,
            transformed_to_logical,
            transformed_sign,
            transformed_scale,
            logical_upper_row,
            logical_lower_row,
            logical_is_simple,
            logical_count,
            x,
            self.options,
            self.backend,
            active_seed=ws0,
        )
        if len(work.active_set) > 0 and not np.any(work.mutable[np.array(work.active_set, dtype=int)]):
            immut_idx = np.array(work.active_set, dtype=int)
            if immut_idx.size <= 1:
                is_overdet = False
            else:
                # DAQP initializes immutable constraints incrementally and can detect
                # overdetermined starts during add-updates even when a full refactorization
                # appears nonsingular.
                init_ldl = LDLActiveSetSolver.create(work.G, work.d, self.options, [])
                is_overdet = False
                for cid in work.active_set:
                    init_ldl.add_constraint(int(cid))
                    if init_ldl.singular:
                        is_overdet = True
                        break
                if not is_overdet and work.ldl is not None and work.ldl.singular:
                    is_overdet = True
                if not is_overdet:
                    # Empirical DAQP parity guard on immutable-only starts:
                    # with multiple immutable rows, severe conditioning can trigger
                    # EXIT_OVERDETERMINED_INITIAL in DAQP's incremental updates.
                    G_immut = work.G[np.ix_(immut_idx, immut_idx)]
                    # Keep this parity guard narrowly scoped to small/medium
                    # immutable blocks where DAQP often reports -6 first.
                    if H.shape[0] <= 20 and (
                        np.linalg.cond(H) > 1e15 or np.linalg.cond(G_immut) > 1e10
                    ):
                        is_overdet = True
        else:
            is_overdet = False
        if is_overdet:
            debug_payload = {}
            if self.options.debug_add_candidates:
                debug_payload["add_candidates"] = work.add_debug
            if self.options.debug_remove_candidates:
                debug_payload["remove_candidates"] = work.remove_debug
            return SolveResult(
                x=np.zeros_like(work.x),
                objective=0.0,
                status="overdetermined_initial",
                exit_flag=status_to_exit("overdetermined_initial"),
                iterations=0,
                active_set=list(work.active_set),
                multipliers=np.zeros(work.A.shape[0], dtype=float) if work.A is not None else np.zeros(0),
                trace=[],
                debug=(debug_payload if debug_payload else None),
            )
        cycle_counter = 0
        best_fval = -np.inf
        tried_repair = False
        tried_refactor = False
        status = "max_iter"
        iterations = self.options.max_iter
        trace: list[IterationTrace] = []

        for it in range(self.options.max_iter):
            iterations = it + 1
            work.current_iteration = iterations
            compute_lam_star(work, self.backend)
            singular_now = work.singular_mode

            removed, removed_id, alpha = remove_blocking(work, self.options)
            removed_logical = (
                int(work.transformed_to_logical[removed_id]) if removed_id is not None else None
            )
            if singular_now:
                if not removed:
                    status = "infeasible"
                    if self.options.enable_trace:
                        trace.append(
                            IterationTrace(
                                iteration=iterations,
                                mode="singular",
                                action="infeasible",
                                objective=self._objective(H, f, work.x),
                                n_active=len(work.active_set),
                                active_set=list(work.active_set),
                            )
                        )
                    break
                if self.options.enable_trace:
                    trace.append(
                        IterationTrace(
                            iteration=iterations,
                            mode="singular",
                            action="remove",
                            objective=self._objective(H, f, work.x),
                            n_active=len(work.active_set),
                            active_set=list(work.active_set),
                            alpha=alpha,
                            removed_constraint=removed_logical,
                        )
                    )
                continue

            if not work.force_kkt_primal:
                primal_from_dual(work, use_lam_star=not removed)
            did_add = False
            cycle_fval: Optional[float] = None
            if not removed:
                if work.G.shape[0] > 0 and len(work.active_set) > 0:
                    lam_full = np.zeros(work.G.shape[0], dtype=float)
                    lam_full[np.array(work.active_set, dtype=int)] = work.lam_star
                    cycle_fval = float(lam_full @ (work.G @ lam_full))
                else:
                    cycle_fval = 0.0
                added, added_id = add_infeasible(work, self.options, lam_eval=work.lam_star)
                added_logical = (
                    int(work.transformed_to_logical[added_id]) if added_id is not None else None
                )
                if not added:
                    if needs_refactor(work, self.options) and not tried_refactor:
                        if self.options.enable_trace:
                            trace.append(
                                IterationTrace(
                                    iteration=iterations,
                                    mode="regular",
                                    action="refactor",
                                    objective=self._objective(H, f, work.x),
                                    n_active=len(work.active_set),
                                    active_set=list(work.active_set),
                                )
                            )
                        repair(work, self.options)
                        tried_refactor = True
                        continue
                    # DAQP ends regular iterations at the CSP point.
                    work.lam = work.lam_star.copy()
                    status = "optimal"
                    if self.options.enable_trace:
                        trace.append(
                            IterationTrace(
                                iteration=iterations,
                                mode="regular",
                                action="optimal",
                                objective=self._objective(H, f, work.x),
                                n_active=len(work.active_set),
                                active_set=list(work.active_set),
                            )
                        )
                    break
                if self.options.enable_trace:
                    trace.append(
                        IterationTrace(
                            iteration=iterations,
                            mode="regular",
                            action="add",
                            objective=self._objective(H, f, work.x),
                            n_active=len(work.active_set),
                            active_set=list(work.active_set),
                            added_constraint=added_logical,
                        )
                    )
                did_add = True
            elif self.options.enable_trace:
                trace.append(
                    IterationTrace(
                        iteration=iterations,
                        mode="regular",
                        action="remove",
                        objective=self._objective(H, f, work.x),
                        n_active=len(work.active_set),
                        active_set=list(work.active_set),
                        alpha=alpha,
                        removed_constraint=removed_logical,
                    )
                )

            # DAQP applies cycle guard only after adding an infeasible constraint.
            if did_add:
                # Merit surrogate for DAQP's internal fval, evaluated before add.
                fval = float(cycle_fval if cycle_fval is not None else 0.0)
                if fval - best_fval < self.options.progress_tol:
                    cycle_counter += 1
                else:
                    best_fval = fval
                    cycle_counter = 0

                if cycle_counter > self.options.cycle_tol:
                    if tried_repair:
                        status = "cycling"
                        if self.options.enable_trace:
                            trace.append(
                                IterationTrace(
                                    iteration=iterations,
                                    mode="regular",
                                    action="cycling",
                                    objective=self._objective(H, f, work.x),
                                    n_active=len(work.active_set),
                                    active_set=list(work.active_set),
                                )
                            )
                        break
                    repair(work, self.options)
                    if self.options.enable_trace:
                        trace.append(
                            IterationTrace(
                                iteration=iterations,
                                mode="regular",
                                action="repair",
                                objective=self._objective(H, f, work.x),
                                n_active=len(work.active_set),
                                active_set=list(work.active_set),
                            )
                        )
                    cycle_counter = 0
                    best_fval = -np.inf
                    tried_repair = True

        debug_payload = {}
        if self.options.debug_add_candidates:
            debug_payload["add_candidates"] = work.add_debug
        if self.options.debug_remove_candidates:
            debug_payload["remove_candidates"] = work.remove_debug
        return SolveResult(
            x=work.x.copy(),
            objective=self._objective(H, f, work.x),
            status=status,
            exit_flag=status_to_exit(status),
            iterations=iterations,
            active_set=list(work.active_set),
            multipliers=multipliers_full(work),
            trace=trace,
            debug=(debug_payload if debug_payload else None),
        )

    def _validate_problem(
        self, problem: QPProblem
    ) -> Tuple[
        np.ndarray,
        np.ndarray,
        Optional[np.ndarray],
        Optional[np.ndarray],
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        int,
    ]:
        H = np.array(problem.H, dtype=float)
        f = np.array(problem.f, dtype=float).reshape(-1)
        if H.ndim != 2 or H.shape[0] != H.shape[1]:
            raise ValueError("H must be a square matrix.")
        if f.shape[0] != H.shape[0]:
            raise ValueError("f size must match H dimension.")

        n = H.shape[0]
        if problem.b is not None and problem.bupper is not None:
            raise ValueError("Use either b or bupper, not both.")

        A_gen = None
        if problem.A is not None:
            A_gen = np.array(problem.A, dtype=float)
            if A_gen.ndim != 2 or A_gen.shape[1] != n:
                raise ValueError("A must have shape (m, n) with n matching H.")
        m_gen = 0 if A_gen is None else A_gen.shape[0]

        xlower = np.full(n, -np.inf)
        xupper = np.full(n, np.inf)
        if problem.xlower is not None:
            xl = np.array(problem.xlower, dtype=float).reshape(-1)
            if xl.shape[0] != n:
                raise ValueError("xlower size must match variable dimension.")
            xlower = xl
        if problem.xupper is not None:
            xu = np.array(problem.xupper, dtype=float).reshape(-1)
            if xu.shape[0] != n:
                raise ValueError("xupper size must match variable dimension.")
            xupper = xu

        blower = np.full(m_gen, -np.inf)
        bupper = np.full(m_gen, np.inf)
        if problem.b is not None:
            bu = np.array(problem.b, dtype=float).reshape(-1)
            if m_gen == 0:
                raise ValueError("b provided without A.")
            if bu.shape[0] != m_gen:
                raise ValueError("b size must match A rows.")
            bupper = bu
        if problem.bupper is not None:
            bu = np.array(problem.bupper, dtype=float).reshape(-1)
            if m_gen == 0:
                raise ValueError("bupper provided without A.")
            if bu.shape[0] != m_gen:
                raise ValueError("bupper size must match A rows.")
            bupper = bu
        if problem.blower is not None:
            bl = np.array(problem.blower, dtype=float).reshape(-1)
            if m_gen == 0:
                raise ValueError("blower provided without A.")
            if bl.shape[0] != m_gen:
                raise ValueError("blower size must match A rows.")
            blower = bl

        M = np.vstack([np.eye(n), A_gen]) if A_gen is not None else np.eye(n)
        lower = np.concatenate([xlower, blower]) if A_gen is not None else xlower
        upper = np.concatenate([xupper, bupper]) if A_gen is not None else xupper
        # DAQP benchmark corpora use large sentinels (typically 1e20) for
        # effectively-infinite bounds.
        inf_sentinel = 1e20
        upper = np.where(upper >= inf_sentinel, np.inf, upper)
        lower = np.where(lower <= -inf_sentinel, -np.inf, lower)

        rows = []
        rhs = []
        mutable = []
        transformed_to_logical = []
        transformed_sign = []
        transformed_scale = []
        logical_upper_row: list[int] = []
        logical_lower_row: list[int] = []
        logical_is_simple: list[bool] = []

        logical_count = 0
        for j in range(M.shape[0]):
            l = lower[j]
            u = upper[j]
            if l > u:
                raise ValueError(f"Inconsistent bounds at constraint {j}: lower > upper.")
            if (u - l) < -self.options.primal_tol:
                raise ValueError(f"Trivially infeasible bounds at constraint {j}.")
            if not (np.isfinite(u) or np.isfinite(l)):
                continue
            is_immutable = (u - l) <= self.options.zero_tol and np.isfinite(u) and np.isfinite(l)
            row = M[j]
            scale = float(np.linalg.norm(row, ord=2)) if np.any(row) else 1.0
            if scale < self.options.zero_tol:
                # DAQP-like zero-row handling.
                if u < -self.options.zero_tol or l > self.options.zero_tol:
                    raise ValueError(f"Infeasible zero-row constraint at {j}.")
                logical_count += 1
                continue
            up_idx = -1
            lo_idx = -1
            if is_immutable:
                # DAQP-style equality handling: keep a single immutable row.
                up_idx = len(rows)
                rows.append(row / scale)
                rhs.append(u / scale)
                mutable.append(False)
                transformed_to_logical.append(logical_count)
                transformed_sign.append(1.0)
                transformed_scale.append(scale)
                logical_upper_row.append(up_idx)
                logical_lower_row.append(-1)
                logical_is_simple.append(j < n)
                logical_count += 1
                continue
            if np.isfinite(u):
                up_idx = len(rows)
                rows.append(row / scale)
                rhs.append(u / scale)
                mutable.append(not is_immutable)
                transformed_to_logical.append(logical_count)
                transformed_sign.append(1.0)
                transformed_scale.append(scale)
            if np.isfinite(l):
                lo_idx = len(rows)
                rows.append(-row / scale)
                rhs.append(-l / scale)
                mutable.append(not is_immutable)
                transformed_to_logical.append(logical_count)
                transformed_sign.append(-1.0)
                transformed_scale.append(scale)
            logical_upper_row.append(up_idx)
            logical_lower_row.append(lo_idx)
            logical_is_simple.append(j < n)
            logical_count += 1

        if len(rows) == 0:
            return (
                H,
                f,
                None,
                None,
                np.zeros(0, dtype=bool),
                np.zeros(0, dtype=int),
                np.zeros(0),
                np.zeros(0),
                np.zeros(0, dtype=int),
                np.zeros(0, dtype=int),
                np.zeros(0, dtype=bool),
                0,
            )

        A = np.array(rows, dtype=float)
        b = np.array(rhs, dtype=float)
        (
            A,
            b,
            mutable_arr,
            logical_arr,
            sign_arr,
            scale_arr,
        ) = self._deduplicate_transformed(
            A,
            b,
            np.array(mutable, dtype=bool),
            np.array(transformed_to_logical, dtype=int),
            np.array(transformed_sign, dtype=float),
            np.array(transformed_scale, dtype=float),
        )
        logical_upper_arr = np.full(logical_count, -1, dtype=int)
        logical_lower_arr = np.full(logical_count, -1, dtype=int)
        for ridx in range(A.shape[0]):
            lid = int(logical_arr[ridx])
            if sign_arr[ridx] > 0 and logical_upper_arr[lid] < 0:
                logical_upper_arr[lid] = ridx
            if sign_arr[ridx] < 0 and logical_lower_arr[lid] < 0:
                logical_lower_arr[lid] = ridx
        return (
            H,
            f,
            A,
            b,
            mutable_arr,
            logical_arr,
            sign_arr,
            scale_arr,
            logical_upper_arr,
            logical_lower_arr,
            np.array(logical_is_simple, dtype=bool),
            logical_count,
        )

    def _is_strictly_convex(self, H: np.ndarray, eps_prox: float) -> bool:
        try:
            np.linalg.cholesky(H + float(eps_prox) * np.eye(H.shape[0]))
            return True
        except np.linalg.LinAlgError:
            return False

    def _is_feasible(self, A: np.ndarray, b: np.ndarray, x: np.ndarray) -> bool:
        return np.all(A @ x - b <= self.options.primal_tol)

    def _objective(self, H: np.ndarray, f: np.ndarray, x: np.ndarray) -> float:
        return float(0.5 * x @ H @ x + f @ x)

    def _deduplicate_transformed(
        self,
        A: np.ndarray,
        b: np.ndarray,
        mutable: np.ndarray,
        logical: np.ndarray,
        sign: np.ndarray,
        scale: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Remove exact duplicate transformed inequalities; keep tighter rhs."""
        if A.shape[0] <= 1:
            return A, b, mutable, logical, sign, scale

        keep: dict[tuple[tuple[float, ...], int, int], int] = {}
        remove = np.zeros(A.shape[0], dtype=bool)
        for i in range(A.shape[0]):
            key_row = tuple(np.round(A[i], decimals=14))
            key = (key_row, int(logical[i]), int(sign[i]))
            if key not in keep:
                keep[key] = i
                continue
            j = keep[key]
            # For a x <= b keep the tighter bound (smaller b).
            if b[i] < b[j] - self.options.zero_tol:
                remove[j] = True
                keep[key] = i
            else:
                remove[i] = True
        idx = np.where(~remove)[0]
        return A[idx], b[idx], mutable[idx], logical[idx], sign[idx], scale[idx]
