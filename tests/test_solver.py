import unittest

import numpy as np

from pyactive_set import ActiveSetSolver, QPProblem, SolverOptions


class ActiveSetSolverTests(unittest.TestCase):
    def test_unconstrained_qp(self) -> None:
        H = np.eye(2)
        f = np.array([-1.0, 2.0])
        qp = QPProblem(H=H, f=f)
        res = ActiveSetSolver().solve(qp)
        expected = -f
        np.testing.assert_allclose(res.x, expected, atol=1e-8)
        self.assertEqual(res.status, "optimal")

    def test_single_active_constraint(self) -> None:
        # min 0.5*(x1^2+x2^2) s.t. x1 + x2 <= -1
        # unconstrained minimizer is (0,0), constrained solution is (-0.5,-0.5).
        H = np.eye(2)
        f = np.zeros(2)
        A = np.array([[1.0, 1.0]])
        b = np.array([-1.0])
        x0 = np.array([-1.0, 0.0])  # feasible start
        qp = QPProblem(H=H, f=f, A=A, b=b)
        res = ActiveSetSolver().solve(qp, x0=x0)
        np.testing.assert_allclose(res.x, np.array([-0.5, -0.5]), atol=1e-7)
        self.assertEqual(res.status, "optimal")
        self.assertTrue(0 in res.active_set)
        self.assertGreaterEqual(res.multipliers[0], -1e-8)

    def test_infeasible_initial_point_is_recovered(self) -> None:
        H = np.eye(1)
        f = np.zeros(1)
        A = np.array([[1.0]])
        b = np.array([0.0])  # x <= 0
        qp = QPProblem(H=H, f=f, A=A, b=b)
        res = ActiveSetSolver().solve(qp, x0=np.array([1.0]))
        self.assertEqual(res.status, "optimal")
        self.assertLessEqual(res.x[0], 1e-8)

    def test_infeasible_initial_point_can_be_rejected(self) -> None:
        H = np.eye(1)
        f = np.zeros(1)
        A = np.array([[1.0]])
        b = np.array([0.0])  # x <= 0
        qp = QPProblem(H=H, f=f, A=A, b=b)
        opts = SolverOptions(require_feasible_start=True)
        with self.assertRaises(ValueError):
            ActiveSetSolver(options=opts).solve(qp, x0=np.array([1.0]))

    def test_negative_multiplier_constraint_gets_dropped(self) -> None:
        # min 0.5*x^2 + x, s.t. x <= 0. True solution is x=-1 with inactive constraint.
        H = np.array([[1.0]])
        f = np.array([1.0])
        A = np.array([[1.0]])
        b = np.array([0.0])
        qp = QPProblem(H=H, f=f, A=A, b=b)
        res = ActiveSetSolver().solve(qp, x0=np.array([0.0]))
        np.testing.assert_allclose(res.x, np.array([-1.0]), atol=1e-7)
        self.assertEqual(res.status, "optimal")
        self.assertEqual(len(res.active_set), 0)

    def test_negative_multiplier_lower_side_gets_dropped(self) -> None:
        # min 0.5*x^2 - x, s.t. x >= 0. True solution is x=1 with inactive lower side.
        H = np.array([[1.0]])
        f = np.array([-1.0])
        A = np.array([[1.0]])
        qp = QPProblem(H=H, f=f, A=A, blower=np.array([0.0]))
        res = ActiveSetSolver().solve(qp, x0=np.array([0.0]))
        np.testing.assert_allclose(res.x, np.array([1.0]), atol=1e-7)
        self.assertEqual(res.status, "optimal")
        self.assertEqual(len(res.active_set), 0)

    def test_warmstart_active_set_seed(self) -> None:
        H = np.eye(2)
        f = np.zeros(2)
        A = np.array([[1.0, 1.0], [-1.0, 0.0]])
        b = np.array([-1.0, 2.0])
        qp = QPProblem(H=H, f=f, A=A, b=b)
        res = ActiveSetSolver().solve(qp, ws0=[1, 0, 0, 999])
        np.testing.assert_allclose(res.x, np.array([-0.5, -0.5]), atol=1e-7)
        self.assertEqual(res.status, "optimal")

    def test_singular_active_set_is_resolved(self) -> None:
        H = np.array([[1.0]])
        f = np.array([0.0])
        A = np.array([[1.0], [1.0]])  # duplicate constraints
        b = np.array([0.0, 0.0])
        qp = QPProblem(H=H, f=f, A=A, b=b)
        res = ActiveSetSolver().solve(qp, ws0=[0, 1], x0=np.array([0.0]))
        self.assertEqual(res.status, "optimal")
        np.testing.assert_allclose(res.x, np.array([0.0]), atol=1e-8)
        self.assertLessEqual(len(res.active_set), 1)

    def test_singular_lower_side_active_set_is_resolved(self) -> None:
        H = np.array([[1.0]])
        f = np.array([0.0])
        A = np.array([[1.0], [1.0]])  # duplicate lower constraints x >= 0
        qp = QPProblem(H=H, f=f, A=A, blower=np.array([0.0, 0.0]))
        res = ActiveSetSolver().solve(qp, ws0=[0, 1], x0=np.array([0.0]))
        self.assertEqual(res.status, "optimal")
        np.testing.assert_allclose(res.x, np.array([0.0]), atol=1e-8)
        self.assertLessEqual(len(res.active_set), 1)

    def test_overdetermined_initial_immutable_singular(self) -> None:
        # Two dependent equalities are immutable at initialization and singular.
        H = np.array([[1.0]])
        f = np.array([0.0])
        A = np.array([[1.0], [2.0]])
        qp = QPProblem(H=H, f=f, A=A, blower=np.array([0.0, 0.0]), bupper=np.array([0.0, 0.0]))
        res = ActiveSetSolver().solve(qp, x0=np.array([1.0]))
        self.assertEqual(res.status, "overdetermined_initial")
        self.assertEqual(res.exit_flag, -6)
        self.assertEqual(res.iterations, 0)
        self.assertAlmostEqual(res.objective, 0.0, places=14)
        np.testing.assert_allclose(res.x, np.array([0.0]), atol=1e-14)

    def test_two_sided_general_constraints(self) -> None:
        # min 0.5*x^2 - 2x with -1 <= x <= 1 => x*=1
        H = np.array([[1.0]])
        f = np.array([-2.0])
        A = np.array([[1.0]])
        qp = QPProblem(H=H, f=f, A=A, blower=np.array([-1.0]), bupper=np.array([1.0]))
        res = ActiveSetSolver().solve(qp, x0=np.array([0.0]))
        self.assertEqual(res.status, "optimal")
        np.testing.assert_allclose(res.x, np.array([1.0]), atol=1e-8)
        # Logical multiplier for upper side should be non-negative.
        self.assertGreaterEqual(res.multipliers[0], -1e-8)

    def test_lower_bound_multiplier_sign(self) -> None:
        # min 0.5*x^2 + 2x with x >= -1 => x*=-1 and lower-bound multiplier should be <=0.
        H = np.array([[1.0]])
        f = np.array([2.0])
        A = np.array([[1.0]])
        qp = QPProblem(H=H, f=f, A=A, blower=np.array([-1.0]))
        res = ActiveSetSolver().solve(qp, x0=np.array([0.0]))
        self.assertEqual(res.status, "optimal")
        np.testing.assert_allclose(res.x, np.array([-1.0]), atol=1e-8)
        self.assertLessEqual(res.multipliers[0], 1e-8)

    def test_simple_bounds_only(self) -> None:
        # min 0.5||x||^2 - [2,2]x with 0<=x<=1 => x=[1,1].
        H = np.eye(2)
        f = np.array([-2.0, -2.0])
        qp = QPProblem(H=H, f=f, xlower=np.zeros(2), xupper=np.ones(2))
        res = ActiveSetSolver().solve(qp, x0=np.array([0.0, 0.0]))
        self.assertEqual(res.status, "optimal")
        np.testing.assert_allclose(res.x, np.array([1.0, 1.0]), atol=1e-8)

    def test_immutable_equality_constraint(self) -> None:
        # Equality via two-sided bound.
        H = np.array([[1.0]])
        f = np.array([0.0])
        A = np.array([[1.0]])
        qp = QPProblem(H=H, f=f, A=A, blower=np.array([0.5]), bupper=np.array([0.5]))
        res = ActiveSetSolver().solve(qp, x0=np.array([0.0]))
        self.assertEqual(res.status, "optimal")
        np.testing.assert_allclose(res.x, np.array([0.5]), atol=1e-8)


if __name__ == "__main__":
    unittest.main()
