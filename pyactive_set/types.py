from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np


@dataclass(frozen=True)
class QPProblem:
    """Convex QP data with DAQP-like two-sided constraint representation."""

    H: np.ndarray
    f: np.ndarray

    # Backward-compatible shorthand for A x <= b.
    A: Optional[np.ndarray] = None
    b: Optional[np.ndarray] = None

    # Two-sided general constraints: blower <= A x <= bupper.
    blower: Optional[np.ndarray] = None
    bupper: Optional[np.ndarray] = None

    # Simple bounds: xlower <= x <= xupper.
    xlower: Optional[np.ndarray] = None
    xupper: Optional[np.ndarray] = None


@dataclass
class SolverOptions:
    max_iter: int = 500
    primal_tol: float = 1e-6
    dual_tol: float = 1e-12
    zero_tol: float = 1e-11
    step_tol: float = 1e-12
    progress_tol: float = 1e-14
    cycle_tol: int = 10
    blocking_expand: float = 1.0
    pivot_tol: float = 1e-6
    sing_tol: float = 3.7e-11
    refactor_tol: float = 1e-9
    eps_prox: float = 0.0
    eta_prox: float = 1e-6
    prox_max_iter: int = 20
    require_feasible_start: bool = False
    enable_trace: bool = False
    debug_add_candidates: bool = False
    debug_remove_candidates: bool = False
    debug_top_k: int = 8


@dataclass(frozen=True)
class IterationTrace:
    iteration: int
    mode: str
    action: str
    objective: float
    n_active: int
    active_set: List[int]
    alpha: Optional[float] = None
    removed_constraint: Optional[int] = None
    added_constraint: Optional[int] = None


@dataclass(frozen=True)
class SolveResult:
    x: np.ndarray
    objective: float
    status: str
    exit_flag: int
    iterations: int
    active_set: List[int]
    multipliers: np.ndarray
    trace: List[IterationTrace] = field(default_factory=list)
    debug: Optional[dict] = None
