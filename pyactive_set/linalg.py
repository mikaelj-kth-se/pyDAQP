from __future__ import annotations

from typing import Protocol, Tuple

import numpy as np


class LinearAlgebraBackend(Protocol):
    def solve(self, M: np.ndarray, rhs: np.ndarray) -> np.ndarray:
        """Solve M x = rhs (or least squares fallback)."""

    def solve_kkt(
        self, H: np.ndarray, Aeq: np.ndarray, grad: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Solve equality-constrained QP Newton system:
        [H Aeq^T; Aeq 0] [p; lambda] = [-grad; 0].
        """


class NumpyBackend:
    """Reference backend using NumPy dense linear algebra."""

    def solve(self, M: np.ndarray, rhs: np.ndarray) -> np.ndarray:
        try:
            return np.linalg.solve(M, rhs)
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(M, rhs, rcond=None)[0]

    def solve_kkt(
        self, H: np.ndarray, Aeq: np.ndarray, grad: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        n = H.shape[0]
        m = Aeq.shape[0]
        if m == 0:
            p = -self.solve(H, grad)
            return p, np.zeros(0)

        K = np.block([[H, Aeq.T], [Aeq, np.zeros((m, m))]])
        rhs = np.concatenate([-grad, np.zeros(m)])
        sol = self.solve(K, rhs)
        p = sol[:n]
        lam = sol[n:]
        return p, lam
