from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

from .types import SolverOptions


@dataclass
class LDLActiveSetSolver:
    """DAQP-style LDL' workspace for active-set dual systems."""

    G: np.ndarray
    d: np.ndarray
    options: SolverOptions
    active_set: List[int]
    L: np.ndarray
    D: np.ndarray
    singular: bool
    sing_ind: int
    xldl: np.ndarray
    zldl: np.ndarray
    reuse_ind: int

    @classmethod
    def create(
        cls, G: np.ndarray, d: np.ndarray, options: SolverOptions, active_set: Sequence[int]
    ) -> "LDLActiveSetSolver":
        solver = cls(
            G=G,
            d=d,
            options=options,
            active_set=[int(i) for i in active_set],
            L=np.zeros((0, 0)),
            D=np.zeros(0),
            singular=False,
            sing_ind=-1,
            xldl=np.zeros(0),
            zldl=np.zeros(0),
            reuse_ind=0,
        )
        solver.refactorize()
        return solver

    def set_active_set(self, active_set: Sequence[int]) -> None:
        self.active_set = [int(i) for i in active_set]
        self.refactorize()

    def add_constraint(self, idx: int) -> None:
        idx = int(idx)
        if idx in self.active_set:
            return
        n = len(self.active_set)
        self.active_set.append(idx)
        if n == 0:
            self.L = np.eye(1)
            self.D = np.array([self.G[idx, idx]], dtype=float)
            if self.D[0] < self.options.sing_tol:
                self.D[0] = 0.0
            self.xldl = np.zeros(1)
            self.zldl = np.zeros(1)
            self.reuse_ind = 0
            self._check_singularity()
            return
        if self.L.shape[0] != n:
            self.refactorize()
            return

        old_idx = np.array(self.active_set[:-1], dtype=int)
        # DAQP-like ordering: l <- L\(G_wk), then scale l_i <- l_i / D_i,
        # then d_new <- G_kk - sum_i l_raw_i * l_scaled_i.
        l_raw = self.G[np.ix_(old_idx, np.array([idx], dtype=int))].reshape(-1).copy()
        for i in range(n):
            if i > 0:
                l_raw[i] -= float(np.dot(self.L[i, :i], l_raw[:i]))

        l_scaled = np.zeros_like(l_raw)
        d_new = float(self.G[idx, idx])
        for i in range(n):
            denom = self.D[i]
            if abs(denom) <= self.options.sing_tol:
                l_scaled[i] = 0.0
            else:
                l_scaled[i] = l_raw[i] / denom
            d_new -= l_raw[i] * l_scaled[i]
        if d_new < self.options.sing_tol:
            d_new = 0.0

        L_new = np.eye(n + 1)
        L_new[:n, :n] = self.L
        L_new[n, :n] = l_scaled
        self.L = L_new
        self.D = np.append(self.D, d_new)
        self.xldl = np.append(self.xldl, 0.0)
        self.zldl = np.append(self.zldl, 0.0)
        self.reuse_ind = min(self.reuse_ind, n)
        self._check_singularity()
        self.pivot_last()

    def remove_constraint(self, pos: int) -> None:
        if pos < 0 or pos >= len(self.active_set):
            return
        n = len(self.active_set)
        if n <= 1:
            self.active_set.pop(pos)
            self.refactorize()
            return

        self.active_set.pop(pos)
        if pos == n - 1:
            # Removing last active constraint is a pure truncation.
            self.L = self.L[:-1, :-1]
            self.D = self.D[:-1]
            self.xldl = self.xldl[:-1]
            self.zldl = self.zldl[:-1]
            self.reuse_ind = min(self.reuse_ind, len(self.active_set))
            self._post_remove_finalize()
            return

        self._remove_ldl_inplace(pos)
        self.reuse_ind = min(self.reuse_ind, pos)
        self._post_remove_finalize()

    def pivot_last(self) -> bool:
        n = len(self.active_set)
        if n < 2 or self.D.shape[0] < n:
            return False
        left = self.D[n - 2]
        right = self.D[n - 1]
        if left < self.options.pivot_tol and left < right:
            self.active_set[-2], self.active_set[-1] = self.active_set[-1], self.active_set[-2]
            self.refactorize()
            return True
        return False

    def refactorize(self) -> None:
        n = len(self.active_set)
        self.singular = False
        self.sing_ind = -1
        if n == 0:
            self.L = np.zeros((0, 0))
            self.D = np.zeros(0)
            self.xldl = np.zeros(0)
            self.zldl = np.zeros(0)
            self.reuse_ind = 0
            return
        idx = np.array(self.active_set, dtype=int)
        Gww = self.G[np.ix_(idx, idx)]
        self.L, self.D = self._ldl_factor(Gww)
        self.xldl = np.zeros(n)
        self.zldl = np.zeros(n)
        self.reuse_ind = 0
        self._check_singularity()

    def solve_lam_star(self) -> np.ndarray:
        n = len(self.active_set)
        if n == 0:
            return np.zeros(0)
        if self.L.shape[0] != n or self.D.shape[0] != n:
            self.refactorize()
        idx = np.array(self.active_set, dtype=int)
        rhs = -self.d[idx]
        if self.singular:
            Gww = self.G[np.ix_(idx, idx)]
            return np.linalg.lstsq(Gww, rhs, rcond=None)[0]
        # Use full forward/back substitution for each CSP solve. This keeps the
        # implementation compact and avoids reuse-state drift on long traces.
        self.xldl[0] = rhs[0]
        for i in range(1, n):
            self.xldl[i] = rhs[i] - np.dot(self.L[i, :i], self.xldl[:i])
        self.zldl[:] = np.divide(
            self.xldl,
            self.D,
            out=np.zeros_like(self.xldl),
            where=np.abs(self.D) > self.options.sing_tol,
        )
        self.reuse_ind = n
        return self._backward_unit_upper(self.L.T, self.zldl.copy())

    def singular_direction(self, is_lower: bool = False) -> np.ndarray:
        """Compute DAQP-like dual direction when active Hessian is singular."""
        n = len(self.active_set)
        if n == 0:
            return np.zeros(0)
        if not self.singular:
            return np.zeros(n)
        k = self.sing_ind
        p = np.zeros(n)
        if k > 0:
            # Solve L_11' p_1 = -L[k, :k] by backward substitution.
            for i in range(k - 1, -1, -1):
                s = -self.L[k, i]
                if i + 1 < k:
                    s -= float(np.dot(self.L[i + 1 : k, i], p[i + 1 : k]))
                p[i] = s
        p[k] = 1.0
        if is_lower:
            p[: k + 1] *= -1.0
        return p

    @property
    def last_diagonal(self) -> float:
        if self.D.size == 0:
            return np.inf
        return float(self.D[-1])

    def _check_singularity(self) -> None:
        if self.D.size == 0:
            self.singular = False
            self.sing_ind = -1
            return
        small = np.where(np.abs(self.D) < self.options.sing_tol)[0]
        if small.size > 0:
            # DAQP's singular handling is update-order driven; prefer the
            # most recently added (largest index) near-singular pivot.
            i = int(small[-1])
            self.singular = True
            self.sing_ind = i
        else:
            self.singular = False
            self.sing_ind = -1

    def _ldl_factor(self, A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = A.shape[0]
        L = np.eye(n)
        D = np.zeros(n)
        for k in range(n):
            if k == 0:
                D[k] = A[k, k]
            else:
                D[k] = A[k, k] - np.dot(L[k, :k] * D[:k], L[k, :k])
            if abs(D[k]) <= self.options.sing_tol:
                D[k] = 0.0
                continue
            for i in range(k + 1, n):
                if k == 0:
                    numer = A[i, k]
                else:
                    numer = A[i, k] - np.dot(L[i, :k] * D[:k], L[k, :k])
                L[i, k] = numer / D[k]
        return L, D

    def _remove_ldl_inplace(self, rm_ind: int) -> None:
        """
        In-place LDL downdate after removing one active row/column.
        Mirrors DAQP's update_LDL_remove logic at dense-array level.
        """
        n_old = self.L.shape[0]
        n_new = n_old - 1

        L_old = self.L
        D_old = self.D

        # Extract removed-column couplings w = L[k+1:, k] used in C1 downdate.
        w = L_old[rm_ind + 1 :, rm_ind].copy()

        # Shift-remove row/column rm_ind from unit-lower L and D.
        L_new = np.eye(n_new)
        for i_new in range(n_new):
            i_old = i_new if i_new < rm_ind else i_new + 1
            for j_new in range(i_new):
                j_old = j_new if j_new < rm_ind else j_new + 1
                L_new[i_new, j_new] = L_old[i_old, j_old]
        D_new = np.delete(D_old, rm_ind).copy()

        # Gill (1974) C1-style low-rank downdate on trailing block.
        alpha = float(D_old[rm_ind])
        n_update = n_old - rm_ind - 1
        for j in range(n_update):
            t = rm_ind + j
            p = float(w[j])
            di_old = float(D_new[t])
            dbar = di_old + alpha * p * p
            D_new[t] = dbar
            if abs(dbar) <= self.options.sing_tol:
                dbar = np.copysign(self.options.sing_tol, dbar if dbar != 0 else 1.0)
            beta = p * alpha / dbar
            alpha = di_old * alpha / dbar
            for r in range(j + 1, n_update):
                u = rm_ind + r
                w[r] -= p * L_new[u, t]
                L_new[u, t] += beta * w[r]

        self.L = L_new
        self.D = D_new
        self.xldl = np.delete(self.xldl, rm_ind)
        self.zldl = np.delete(self.zldl, rm_ind)

    def _post_remove_finalize(self) -> None:
        """
        DAQP-like post-remove handling:
        - if last diagonal is near-singular, mark singular at last index
        - otherwise attempt pivot_last for numerical improvement
        """
        n = len(self.active_set)
        if n == 0:
            self.singular = False
            self.sing_ind = -1
            return
        if self.D[n - 1] < self.options.sing_tol:
            self.singular = True
            self.sing_ind = n - 1
            self.D[n - 1] = 0.0
            return
        self.singular = False
        self.sing_ind = -1
        self.pivot_last()

    def _forward_unit_lower(self, L: np.ndarray, b: np.ndarray) -> np.ndarray:
        n = b.shape[0]
        x = np.zeros(n)
        for i in range(n):
            x[i] = b[i] - np.dot(L[i, :i], x[:i])
        return x

    def _backward_unit_upper(self, U: np.ndarray, b: np.ndarray) -> np.ndarray:
        n = b.shape[0]
        x = np.zeros(n)
        for i in range(n - 1, -1, -1):
            x[i] = b[i] - np.dot(U[i, i + 1 :], x[i + 1 :])
        return x
