"""Minimal active-set QP solver package."""

from .linalg import LinearAlgebraBackend, NumpyBackend
from .ldl import LDLActiveSetSolver
from .solver import ActiveSetSolver
from .status import (
    EXIT_CYCLE,
    EXIT_INFEASIBLE,
    EXIT_ITERLIMIT,
    EXIT_NONCONVEX,
    EXIT_OPTIMAL,
    EXIT_OVERDETERMINED_INITIAL,
    EXIT_SOFT_OPTIMAL,
    EXIT_UNBOUNDED,
)
from .types import IterationTrace, QPProblem, SolveResult, SolverOptions

__all__ = [
    "ActiveSetSolver",
    "LDLActiveSetSolver",
    "LinearAlgebraBackend",
    "NumpyBackend",
    "IterationTrace",
    "QPProblem",
    "SolveResult",
    "SolverOptions",
    "EXIT_SOFT_OPTIMAL",
    "EXIT_OPTIMAL",
    "EXIT_INFEASIBLE",
    "EXIT_CYCLE",
    "EXIT_UNBOUNDED",
    "EXIT_ITERLIMIT",
    "EXIT_NONCONVEX",
    "EXIT_OVERDETERMINED_INITIAL",
]
