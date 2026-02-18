import unittest

import numpy as np

from pyactive_set.ldl import LDLActiveSetSolver
from pyactive_set.types import SolverOptions


class LDLActiveSetSolverTests(unittest.TestCase):
    def test_ldl_matches_dense_solution(self) -> None:
        rng = np.random.default_rng(7)
        B = rng.standard_normal((6, 6))
        G = B.T @ B + 1e-2 * np.eye(6)
        d = rng.standard_normal(6)
        active = [0, 2, 5]
        ldl = LDLActiveSetSolver.create(G, d, SolverOptions(), active)
        lam = ldl.solve_lam_star()
        idx = np.array(active, dtype=int)
        lam_ref = np.linalg.solve(G[np.ix_(idx, idx)], -d[idx])
        np.testing.assert_allclose(lam, lam_ref, atol=1e-8)

    def test_incremental_add_and_remove(self) -> None:
        rng = np.random.default_rng(11)
        B = rng.standard_normal((5, 5))
        G = B.T @ B + 1e-2 * np.eye(5)
        d = rng.standard_normal(5)
        opts = SolverOptions()
        ldl = LDLActiveSetSolver.create(G, d, opts, [0, 2])

        ldl.add_constraint(4)
        idx_add = np.array(ldl.active_set, dtype=int)
        lam_add = ldl.solve_lam_star()
        ref_add = np.linalg.solve(G[np.ix_(idx_add, idx_add)], -d[idx_add])
        np.testing.assert_allclose(lam_add, ref_add, atol=1e-8)

        ldl.remove_constraint(1)
        idx_rm = np.array(ldl.active_set, dtype=int)
        lam_rm = ldl.solve_lam_star()
        ref_rm = np.linalg.solve(G[np.ix_(idx_rm, idx_rm)], -d[idx_rm])
        np.testing.assert_allclose(lam_rm, ref_rm, atol=1e-8)

    def test_pivot_last_swaps_when_diagonal_tiny(self) -> None:
        G = np.diag([1e-8, 1.0, 1.0])
        d = np.zeros(3)
        opts = SolverOptions(pivot_tol=1e-6)
        ldl = LDLActiveSetSolver.create(G, d, opts, [0, 1])
        swapped = ldl.pivot_last()
        self.assertTrue(swapped)
        self.assertEqual(ldl.active_set, [1, 0])

    def test_random_incremental_matches_refactor(self) -> None:
        rng = np.random.default_rng(123)
        n = 10
        B = rng.standard_normal((n, n))
        G = B.T @ B + 1e-3 * np.eye(n)
        d = rng.standard_normal(n)
        opts = SolverOptions()

        ldl = LDLActiveSetSolver.create(G, d, opts, [])
        remaining = list(range(n))
        rng.shuffle(remaining)

        # Incremental adds.
        for k in range(n):
            idx = remaining[k]
            ldl.add_constraint(idx)
            ref = LDLActiveSetSolver.create(G, d, opts, ldl.active_set)
            lam = ldl.solve_lam_star()
            lam_ref = ref.solve_lam_star()
            np.testing.assert_allclose(lam, lam_ref, atol=1e-8)

        # Random removals.
        for _ in range(n):
            if not ldl.active_set:
                break
            rm_pos = int(rng.integers(0, len(ldl.active_set)))
            ldl.remove_constraint(rm_pos)
            ref = LDLActiveSetSolver.create(G, d, opts, ldl.active_set)
            lam = ldl.solve_lam_star()
            lam_ref = ref.solve_lam_star()
            np.testing.assert_allclose(lam, lam_ref, atol=1e-8)


if __name__ == "__main__":
    unittest.main()
