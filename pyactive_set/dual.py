from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from .ldl import LDLActiveSetSolver
from .linalg import LinearAlgebraBackend
from .types import SolverOptions


@dataclass
class DualWorkspace:
    H: np.ndarray
    f: np.ndarray
    A: Optional[np.ndarray]
    b: Optional[np.ndarray]
    mutable: np.ndarray
    transformed_to_logical: np.ndarray
    transformed_sign: np.ndarray
    transformed_scale: np.ndarray
    logical_upper_row: np.ndarray
    logical_lower_row: np.ndarray
    logical_is_simple: np.ndarray
    logical_count: int
    Hinv: np.ndarray
    G: np.ndarray
    d: np.ndarray
    add_scale: np.ndarray
    x: np.ndarray
    active_set: List[int]
    lam: np.ndarray
    lam_star: np.ndarray
    ldl: Optional[LDLActiveSetSolver]
    singular_mode: bool
    force_kkt_primal: bool
    current_iteration: int = 0
    add_debug: Optional[List[dict]] = None
    remove_debug: Optional[List[dict]] = None


def build_workspace(
    H: np.ndarray,
    f: np.ndarray,
    A: Optional[np.ndarray],
    b: Optional[np.ndarray],
    mutable: Optional[np.ndarray],
    transformed_to_logical: Optional[np.ndarray],
    transformed_sign: Optional[np.ndarray],
    transformed_scale: Optional[np.ndarray],
    logical_upper_row: Optional[np.ndarray],
    logical_lower_row: Optional[np.ndarray],
    logical_is_simple: Optional[np.ndarray],
    logical_count: int,
    x0: np.ndarray,
    options: SolverOptions,
    backend: LinearAlgebraBackend,
    active_seed: Optional[Sequence[int]] = None,
) -> DualWorkspace:
    n = H.shape[0]
    eye = np.eye(n)
    Hinv = backend.solve(H, eye)

    if A is None:
        G = np.zeros((0, 0))
        d = np.zeros(0)
        return DualWorkspace(
            H=H,
            f=f,
            A=None,
            b=None,
            mutable=np.zeros(0, dtype=bool),
            transformed_to_logical=np.zeros(0, dtype=int),
            transformed_sign=np.zeros(0),
            transformed_scale=np.zeros(0),
            logical_upper_row=np.zeros(0, dtype=int),
            logical_lower_row=np.zeros(0, dtype=int),
            logical_is_simple=np.zeros(0, dtype=bool),
            logical_count=logical_count,
            Hinv=Hinv,
            G=G,
            d=d,
            add_scale=np.zeros(0),
            x=x0.copy(),
            active_set=[],
            lam=np.zeros(0),
            lam_star=np.zeros(0),
            ldl=None,
            singular_mode=False,
            force_kkt_primal=False,
            current_iteration=0,
            add_debug=[] if options.debug_add_candidates else None,
            remove_debug=[] if options.debug_remove_candidates else None,
        )

    AHinv = A @ Hinv
    G = AHinv @ A.T
    d = b + AHinv @ f
    # DAQP-like add scan scaling: normalize candidate magnitudes by M-row norm,
    # where ||M_i|| = sqrt(G_ii) in transformed coordinates.
    add_scale = np.ones(A.shape[0], dtype=float)
    gdiag = np.diag(G)
    valid = gdiag > options.zero_tol
    add_scale[valid] = 1.0 / np.sqrt(gdiag[valid])

    if active_seed is not None:
        active_set = [int(i) for i in active_seed if 0 <= int(i) < A.shape[0]]
        # Preserve order but remove duplicates.
        active_set = list(dict.fromkeys(active_set))
        if mutable is not None:
            for i, is_mut in enumerate(mutable):
                if not is_mut and i not in active_set:
                    active_set.append(i)
    else:
        # DAQP-like default warm start: only immutable constraints start active.
        active_set = []
        if mutable is not None:
            for i, is_mut in enumerate(mutable):
                if not is_mut and i not in active_set:
                    active_set.append(i)
    lam = np.ones(len(active_set))

    return DualWorkspace(
        H=H,
        f=f,
        A=A,
        b=b,
        mutable=np.ones(A.shape[0], dtype=bool) if mutable is None else mutable.copy(),
        transformed_to_logical=(
            np.arange(A.shape[0], dtype=int)
            if transformed_to_logical is None
            else transformed_to_logical.copy()
        ),
        transformed_sign=(
            np.ones(A.shape[0], dtype=float)
            if transformed_sign is None
            else transformed_sign.copy()
        ),
        transformed_scale=(
            np.ones(A.shape[0], dtype=float)
            if transformed_scale is None
            else transformed_scale.copy()
        ),
        logical_upper_row=(
            np.full(logical_count, -1, dtype=int)
            if logical_upper_row is None
            else logical_upper_row.copy()
        ),
        logical_lower_row=(
            np.full(logical_count, -1, dtype=int)
            if logical_lower_row is None
            else logical_lower_row.copy()
        ),
        logical_is_simple=(
            np.zeros(logical_count, dtype=bool)
            if logical_is_simple is None
            else logical_is_simple.copy()
        ),
        logical_count=logical_count,
        Hinv=Hinv,
        G=G,
        d=d,
        add_scale=add_scale,
        x=x0.copy(),
        active_set=active_set,
        lam=lam,
        lam_star=np.zeros_like(lam),
        ldl=LDLActiveSetSolver.create(G, d, options, active_set),
        singular_mode=False,
        force_kkt_primal=False,
        current_iteration=0,
        add_debug=[] if options.debug_add_candidates else None,
        remove_debug=[] if options.debug_remove_candidates else None,
    )


def compute_lam_star(work: DualWorkspace, backend: LinearAlgebraBackend) -> np.ndarray:
    if len(work.active_set) == 0:
        work.lam_star = np.zeros(0)
        work.singular_mode = False
        return work.lam_star

    if work.ldl is not None:
        if work.ldl.singular:
            active = np.array(work.active_set, dtype=int)
            has_mutable_active = np.any(work.mutable[active]) if active.size > 0 else False
            if has_mutable_active:
                # Active-set rows are already transformed to <= form; use the
                # algebraic singular direction directly without side-sign flip.
                work.lam_star = work.ldl.singular_direction(is_lower=False)
                work.singular_mode = True
                work.force_kkt_primal = False
            else:
                # Immutable-only singular block: solve primal KKT directly.
                idx = np.array(work.active_set, dtype=int)
                Aeq = work.A[idx, :]
                beq = work.b[idx]
                n = work.H.shape[0]
                m = Aeq.shape[0]
                K = np.block([[work.H, Aeq.T], [Aeq, np.zeros((m, m))]])
                rhs = np.concatenate([-work.f, beq])
                sol = backend.solve(K, rhs)
                work.x = np.array(sol[:n], dtype=float)
                work.lam_star = np.array(sol[n:], dtype=float)
                work.singular_mode = False
                work.force_kkt_primal = True
        else:
            work.lam_star = work.ldl.solve_lam_star()
            work.singular_mode = False
            work.force_kkt_primal = False
    else:
        idx = np.array(work.active_set, dtype=int)
        Gww = work.G[np.ix_(idx, idx)]
        d_w = work.d[idx]
        work.lam_star = -backend.solve(Gww, d_w)
        work.singular_mode = False
        work.force_kkt_primal = False
    return work.lam_star


def remove_blocking(
    work: DualWorkspace, options: SolverOptions
) -> tuple[bool, Optional[int], Optional[float]]:
    if work.lam_star.size == 0:
        return False, None, None

    rm_ind = None
    alpha = np.inf
    dbg_candidates: list[dict] = []
    for i, lstar in enumerate(work.lam_star):
        if i < work.mutable.shape[0] and not work.mutable[work.active_set[i]]:
            continue
        row = work.active_set[i]
        sign = work.transformed_sign[row]
        lstar_signed = sign * lstar

        # DAQP-like branch: check dual feasibility with side-dependent sign conventions.
        if sign < 0:  # lower side in original formulation
            if lstar_signed < options.dual_tol:
                continue
        else:  # upper side in original formulation
            if lstar_signed > -options.dual_tol:
                continue

        if work.singular_mode:
            p = lstar
        else:
            p = lstar - work.lam[i]

        cand = -work.lam[i] / p
        if options.debug_remove_candidates:
            dbg_candidates.append(
                {
                    "ws_index": int(i),
                    "row": int(row),
                    "logical": int(work.transformed_to_logical[row]),
                    "side": "upper" if sign > 0 else "lower",
                    "lam": float(work.lam[i]),
                    "lam_star": float(lstar),
                    "p": float(p),
                    "alpha_cand": float(cand),
                }
            )
        if cand < alpha:
            alpha = cand
            rm_ind = i

    if options.debug_remove_candidates and work.remove_debug is not None:
        top_k = max(1, int(options.debug_top_k))
        top = sorted(dbg_candidates, key=lambda c: (c["alpha_cand"], c["ws_index"]))[:top_k]
        chosen = None
        if rm_ind is not None:
            row = int(work.active_set[rm_ind])
            chosen = {
                "ws_index": int(rm_ind),
                "row": row,
                "logical": int(work.transformed_to_logical[row]),
                "side": "upper" if work.transformed_sign[row] > 0 else "lower",
                "alpha": float(alpha),
            }
        work.remove_debug.append(
            {
                "iteration": int(work.current_iteration),
                "mode": "singular" if work.singular_mode else "regular",
                "active_set": [int(v) for v in work.active_set],
                "candidate_count": int(len(dbg_candidates)),
                "top_candidates": top,
                "chosen": chosen,
                "removed": rm_ind is not None,
            }
        )

    if rm_ind is None:
        return False, None, None

    alpha = float(alpha * options.blocking_expand)
    if work.singular_mode:
        work.lam = work.lam + alpha * work.lam_star
    else:
        work.lam = work.lam + alpha * (work.lam_star - work.lam)
    removed_id = work.active_set[rm_ind]
    old_ids = list(work.active_set)
    old_lam = np.delete(work.lam, rm_ind)
    old_lam_star = np.delete(work.lam_star, rm_ind)
    work.active_set.pop(rm_ind)
    if work.ldl is not None:
        work.ldl.remove_constraint(rm_ind)
        work.active_set = list(work.ldl.active_set)
    if len(work.active_set) == 0:
        work.lam = np.zeros(0)
        work.lam_star = np.zeros(0)
        return True, removed_id, alpha

    id_to_pos = {cid: i for i, cid in enumerate(c for c in old_ids if c != removed_id)}
    work.lam = np.array([old_lam[id_to_pos[cid]] for cid in work.active_set], dtype=float)
    work.lam_star = np.array(
        [old_lam_star[id_to_pos[cid]] for cid in work.active_set], dtype=float
    )
    work.singular_mode = False
    return True, removed_id, alpha


def add_infeasible(
    work: DualWorkspace, options: SolverOptions, lam_eval: Optional[np.ndarray] = None
) -> tuple[bool, Optional[int]]:
    if work.A is None:
        return False, None
    residual = work.A @ work.x - work.b
    active = np.zeros(work.A.shape[0], dtype=bool)
    if len(work.active_set) > 0:
        active[np.array(work.active_set, dtype=int)] = True
    logical_active = np.zeros(work.logical_count, dtype=bool)
    if len(work.active_set) > 0:
        logical_active[work.transformed_to_logical[np.array(work.active_set, dtype=int)]] = True

    best_row = None
    best_score = float(options.primal_tol)
    scan_rank = 0

    dbg_candidates: list[dict] = []

    def _record_candidate(
        row: int,
        score: float,
        jlog: int,
        side: str,
    ) -> None:
        nonlocal scan_rank
        if options.debug_add_candidates:
            dbg_candidates.append(
                {
                    "row": int(row),
                    "logical": int(jlog),
                    "side": side,
                    "is_simple": bool(work.logical_is_simple[jlog]),
                    "score": float(score),
                    "residual": float(residual[row]),
                    "residual_raw": float(residual[row] * work.transformed_scale[row]),
                    "scan_rank": int(scan_rank),
                }
            )
        scan_rank += 1

    def consider_logical(jlog: int) -> None:
        nonlocal best_row, best_score
        # DAQP stores activity per original constraint ID (not per side):
        # if one side is active, the constraint is considered active.
        if logical_active[jlog]:
            return
        row_u = int(work.logical_upper_row[jlog])
        if row_u >= 0 and work.mutable[row_u] and not active[row_u]:
            scale_u = float(work.add_scale[row_u])
            score_u = float(residual[row_u] * scale_u)
            _record_candidate(row_u, score_u, jlog, "upper")
            if score_u > (best_score + options.step_tol):
                best_score = score_u
                best_row = row_u
            else:
                row_l = int(work.logical_lower_row[jlog])
                if row_l >= 0 and work.mutable[row_l] and not active[row_l]:
                    scale_l = float(work.add_scale[row_l])
                    score_l = float(residual[row_l] * scale_l)
                    _record_candidate(row_l, score_l, jlog, "lower")
                    if score_l > (best_score + options.step_tol):
                        best_score = score_l
                        best_row = row_l
            return
        row_l = int(work.logical_lower_row[jlog])
        if row_l >= 0 and work.mutable[row_l] and not active[row_l]:
            scale_l = float(work.add_scale[row_l])
            score_l = float(residual[row_l] * scale_l)
            _record_candidate(row_l, score_l, jlog, "lower")
            if score_l > (best_score + options.step_tol):
                best_score = score_l
                best_row = row_l

    for jlog in range(work.logical_count):
        if work.logical_is_simple[jlog]:
            consider_logical(jlog)
    for jlog in range(work.logical_count):
        if not work.logical_is_simple[jlog]:
            consider_logical(jlog)

    if options.debug_add_candidates and work.add_debug is not None:
        top_k = max(1, int(options.debug_top_k))
        top = sorted(dbg_candidates, key=lambda c: (-c["score"], c["scan_rank"]))[:top_k]
        chosen = None
        if best_row is not None:
            chosen = {
                "row": int(best_row),
                "logical": int(work.transformed_to_logical[best_row]),
                "side": "upper" if work.transformed_sign[best_row] > 0 else "lower",
                "score": float(best_score),
            }
        work.add_debug.append(
            {
                "iteration": int(work.current_iteration),
                "active_set": [int(v) for v in work.active_set],
                "candidate_count": int(len(dbg_candidates)),
                "top_candidates": top,
                "chosen": chosen,
                "added": best_row is not None,
            }
        )

    if best_row is None:
        return False, None

    j = best_row
    old_ids = list(work.active_set)
    if lam_eval is not None and lam_eval.shape[0] == len(work.active_set):
        # DAQP swaps lam <- lam_star before adding an infeasible constraint.
        lam_base = lam_eval.copy()
    else:
        lam_base = work.lam.copy()
    old_lam = lam_base.copy()
    old_lam_star = lam_base.copy()
    work.active_set.append(j)
    if work.ldl is not None:
        work.ldl.add_constraint(j)
        work.active_set = list(work.ldl.active_set)
    id_to_pos = {cid: i for i, cid in enumerate(old_ids)}
    lam_new = 1.0 if work.transformed_sign[j] > 0 else -1.0
    work.lam = np.array(
        [lam_new if cid == j else old_lam[id_to_pos[cid]] for cid in work.active_set], dtype=float
    )
    work.lam_star = np.array(
        [lam_new if cid == j else old_lam_star[id_to_pos[cid]] for cid in work.active_set],
        dtype=float,
    )
    work.singular_mode = False
    return True, j


def primal_from_dual(work: DualWorkspace, use_lam_star: bool = False) -> np.ndarray:
    if work.A is None or len(work.active_set) == 0:
        g = work.f
    else:
        lam_full = np.zeros(work.A.shape[0])
        lam_src = work.lam_star if use_lam_star else work.lam
        lam_full[np.array(work.active_set, dtype=int)] = lam_src
        g = work.f + work.A.T @ lam_full
    # Prefer direct solve for improved stability on ill-conditioned Hessians.
    try:
        work.x = np.linalg.solve(work.H, -g)
    except np.linalg.LinAlgError:
        work.x = np.linalg.lstsq(work.H, -g, rcond=None)[0]
    return work.x


def repair(work: DualWorkspace, options: SolverOptions) -> None:
    if work.A is None:
        work.active_set = []
        work.lam = np.zeros(0)
        work.lam_star = np.zeros(0)
        return
    slack = work.b - work.A @ work.x
    work.active_set = [i for i, s in enumerate(slack) if abs(s) <= options.primal_tol]
    for i, is_mut in enumerate(work.mutable):
        if not is_mut and i not in work.active_set:
            work.active_set.append(i)
    if work.ldl is not None:
        work.ldl.set_active_set(work.active_set)
        work.active_set = list(work.ldl.active_set)
    work.lam = np.ones(len(work.active_set))
    work.lam_star = np.ones(len(work.active_set))
    work.singular_mode = False


def needs_refactor(work: DualWorkspace, options: SolverOptions) -> bool:
    if work.ldl is None or len(work.active_set) <= 2:
        return False
    return work.ldl.last_diagonal < options.refactor_tol


def multipliers_full(work: DualWorkspace) -> np.ndarray:
    if work.A is None:
        return np.zeros(work.logical_count)
    out = np.zeros(work.logical_count)
    if len(work.active_set) > 0:
        active = np.array(work.active_set, dtype=int)
        logical = work.transformed_to_logical[active]
        signed = work.transformed_sign[active] * (work.lam / work.transformed_scale[active])
        for li, val in zip(logical, signed):
            out[li] += val
    return out
