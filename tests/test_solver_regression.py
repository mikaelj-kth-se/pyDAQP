import unittest

import numpy as np

from pyactive_set import ActiveSetSolver, QPProblem, SolverOptions
from pyactive_set import EXIT_ITERLIMIT, EXIT_NONCONVEX, EXIT_OPTIMAL


class SolverRegressionTests(unittest.TestCase):
    def test_random_strictly_feasible_origin_case(self) -> None:
        rng = np.random.default_rng(42)
        n = 4
        m = 10
        M = rng.standard_normal((n, n))
        H = M.T @ M + 0.2 * np.eye(n)
        f = np.zeros(n)
        A = rng.standard_normal((m, n))
        b = np.ones(m)  # x=0 is strictly feasible
        qp = QPProblem(H=H, f=f, A=A, b=b)
        res = ActiveSetSolver().solve(qp)
        self.assertEqual(res.status, "optimal")
        np.testing.assert_allclose(res.x, np.zeros(n), atol=1e-7)
        self.assertTrue(np.all(A @ res.x - b <= 1e-7))

    def test_max_iter_status(self) -> None:
        H = np.eye(2)
        f = np.array([1.0, -2.0])
        A = np.array([[1.0, 0.0], [0.0, 1.0]])
        b = np.array([0.0, 0.0])
        qp = QPProblem(H=H, f=f, A=A, b=b)
        opts = SolverOptions(max_iter=1)
        res = ActiveSetSolver(options=opts).solve(qp, x0=np.array([0.0, 0.0]))
        self.assertEqual(res.status, "max_iter")
        self.assertEqual(res.exit_flag, EXIT_ITERLIMIT)

    def test_kkt_stationarity_for_active_constraints(self) -> None:
        # Solution should be at x=[0,0] with both constraints active and lambda=[1,2].
        H = np.eye(2)
        f = np.array([-1.0, -2.0])
        A = np.eye(2)
        b = np.zeros(2)
        qp = QPProblem(H=H, f=f, A=A, b=b)
        res = ActiveSetSolver().solve(qp, x0=np.array([0.0, 0.0]))
        self.assertEqual(res.status, "optimal")
        grad = H @ res.x + f
        stationarity = grad + A.T @ res.multipliers
        np.testing.assert_allclose(stationarity, np.zeros(2), atol=1e-7)
        self.assertTrue(np.all(res.multipliers >= -1e-8))

    def test_trace_events_are_emitted(self) -> None:
        H = np.eye(2)
        f = np.zeros(2)
        A = np.array([[1.0, 1.0]])
        b = np.array([-1.0])
        qp = QPProblem(H=H, f=f, A=A, b=b)
        opts = SolverOptions(enable_trace=True)
        res = ActiveSetSolver(options=opts).solve(qp, x0=np.array([-1.0, 0.0]))
        self.assertGreaterEqual(len(res.trace), 1)
        self.assertEqual(res.trace[-1].action, "optimal")
        self.assertEqual(res.trace[-1].mode, "regular")
        self.assertEqual(res.exit_flag, EXIT_OPTIMAL)

    def test_prox_outer_loop_converges(self) -> None:
        H = np.eye(1)
        f = np.array([-1.0])
        A = np.array([[1.0]])
        b = np.array([0.0])  # x <= 0 => optimum x=0
        qp = QPProblem(H=H, f=f, A=A, b=b)
        opts = SolverOptions(eps_prox=1.0, eta_prox=1e-8, prox_max_iter=20)
        res = ActiveSetSolver(options=opts).solve(qp, x0=np.array([1.0]))
        self.assertEqual(res.status, "optimal")
        np.testing.assert_allclose(res.x, np.array([0.0]), atol=1e-7)

    def test_prox_outer_loop_max_iter_status(self) -> None:
        H = np.eye(1)
        f = np.array([-1.0])
        A = np.array([[1.0]])
        b = np.array([0.0])
        qp = QPProblem(H=H, f=f, A=A, b=b)
        opts = SolverOptions(eps_prox=1.0, eta_prox=0.0, prox_max_iter=1)
        res = ActiveSetSolver(options=opts).solve(qp, x0=np.array([1.0]))
        self.assertEqual(res.status, "prox_max_iter")

    def test_scaled_unscaled_constraints_equivalent(self) -> None:
        # x <= 1 and 2x <= 2 should represent same feasible set and solution.
        H = np.array([[1.0]])
        f = np.array([-2.0])
        qp_unscaled = QPProblem(H=H, f=f, A=np.array([[1.0]]), b=np.array([1.0]))
        qp_scaled = QPProblem(H=H, f=f, A=np.array([[2.0]]), b=np.array([2.0]))
        sol = ActiveSetSolver()
        r1 = sol.solve(qp_unscaled, x0=np.array([0.0]))
        r2 = sol.solve(qp_scaled, x0=np.array([0.0]))
        self.assertEqual(r1.status, "optimal")
        self.assertEqual(r2.status, "optimal")
        np.testing.assert_allclose(r1.x, r2.x, atol=1e-8)
        # Multipliers are in original row units; compare A^T*lambda equivalence.
        force1 = qp_unscaled.A.T @ r1.multipliers
        force2 = qp_scaled.A.T @ r2.multipliers
        np.testing.assert_allclose(force1, force2, atol=1e-7)

    def test_add_infeasible_tie_prefers_simple_block(self) -> None:
        # Both simple and general upper constraints are equally violated at unconstrained minimizer x=3.
        # DAQP-style scan checks simple block first and should add that side first.
        H = np.array([[1.0]])
        f = np.array([-3.0])
        qp = QPProblem(H=H, f=f, A=np.array([[1.0]]), b=np.array([1.0]), xupper=np.array([1.0]))
        opts = SolverOptions(enable_trace=True)
        res = ActiveSetSolver(options=opts).solve(qp, x0=np.array([0.0]))
        self.assertEqual(res.status, "optimal")
        add_events = [ev for ev in res.trace if ev.action == "add"]
        self.assertGreaterEqual(len(add_events), 1)
        # In transformed order, simple upper row is created before general upper row.
        self.assertEqual(add_events[0].added_constraint, 0)

    def test_singular_hessian_reports_nonconvex_like_daqp(self) -> None:
        H = np.zeros((1, 1))
        f = np.array([0.0])
        qp = QPProblem(H=H, f=f)
        res = ActiveSetSolver().solve(qp)
        self.assertEqual(res.status, "nonconvex")
        self.assertEqual(res.exit_flag, EXIT_NONCONVEX)


if __name__ == "__main__":
    unittest.main()
