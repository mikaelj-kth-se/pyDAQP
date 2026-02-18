import unittest

from pyactive_set.differential import DiffThresholds, compare_case, parse_daqp_summary, rank_causes


class DifferentialTests(unittest.TestCase):
    def test_parse_daqp_summary(self) -> None:
        text = "\n".join(
            [
                "exitflag=1 fval=-0.5",
                "x[0]=1",
                "x[1]=-2",
                "lam[0]=0",
                "lam[1]=3",
            ]
        )
        got = parse_daqp_summary(text)
        self.assertEqual(got["exit_flag"], 1)
        self.assertAlmostEqual(got["objective"], -0.5)
        self.assertEqual(got["x"], [1.0, -2.0])
        self.assertEqual(got["lam"], [0.0, 3.0])

    def test_compare_case_detects_core_mismatches(self) -> None:
        th = DiffThresholds(
            objective_abs_tol=1e-8,
            objective_rel_tol=1e-8,
            x_inf_tol=1e-8,
            lam_inf_tol=1e-8,
            trace_prefix_min=2,
            trace_ratio_min=1.0,
            require_trace_len_match=True,
        )
        row = compare_case(
            case_name="c1",
            py_status="optimal",
            py_exit_flag=1,
            py_objective=-1.0,
            py_x=[0.0, 0.0],
            py_lam=[0.0, 0.0],
            py_trace_cmp={"prefix_match": 1, "sequence_ratio": 0.5, "py_events": 2, "daqp_events": 3},
            daqp_status="max_iter",
            daqp_exit_flag=-4,
            daqp_objective=-1.2,
            daqp_x=[1.0, 0.0],
            daqp_lam=[0.0, 2.0],
            thresholds=th,
        )
        self.assertFalse(row["is_match"])
        self.assertIn("exit_flag_mismatch", row["causes"])
        self.assertIn("status_mismatch", row["causes"])
        self.assertNotIn("objective_mismatch", row["causes"])
        self.assertNotIn("x_inf_mismatch", row["causes"])
        self.assertNotIn("lam_inf_mismatch", row["causes"])
        self.assertNotIn("trace_prefix_mismatch", row["causes"])
        self.assertNotIn("trace_ratio_mismatch", row["causes"])
        self.assertNotIn("trace_length_mismatch", row["causes"])

    def test_compare_case_detects_numeric_mismatches_when_both_optimal(self) -> None:
        th = DiffThresholds(
            objective_abs_tol=1e-8,
            objective_rel_tol=1e-8,
            x_inf_tol=1e-8,
            lam_inf_tol=1e-8,
            trace_prefix_min=2,
            trace_ratio_min=1.0,
            require_trace_len_match=True,
        )
        row = compare_case(
            case_name="c2",
            py_status="optimal",
            py_exit_flag=1,
            py_objective=-1.0,
            py_x=[0.0, 0.0],
            py_lam=[0.0, 0.0],
            py_trace_cmp={"prefix_match": 1, "sequence_ratio": 0.5, "py_events": 2, "daqp_events": 3},
            daqp_status="optimal",
            daqp_exit_flag=1,
            daqp_objective=-1.2,
            daqp_x=[1.0, 0.0],
            daqp_lam=[0.0, 2.0],
            thresholds=th,
        )
        self.assertFalse(row["is_match"])
        self.assertIn("objective_mismatch", row["causes"])
        self.assertIn("x_inf_mismatch", row["causes"])
        self.assertIn("lam_inf_mismatch", row["causes"])
        self.assertIn("trace_prefix_mismatch", row["causes"])
        self.assertIn("trace_ratio_mismatch", row["causes"])
        self.assertIn("trace_length_mismatch", row["causes"])

    def test_compare_case_allows_nonunique_primal(self) -> None:
        th = DiffThresholds(
            objective_abs_tol=1e-8,
            objective_rel_tol=1e-8,
            x_inf_tol=1e-8,
            lam_inf_tol=1e-8,
            trace_prefix_min=0,
            trace_ratio_min=1.0,
            require_trace_len_match=True,
        )
        row = compare_case(
            case_name="c3",
            py_status="optimal",
            py_exit_flag=1,
            py_objective=-1.0,
            py_x=[0.0, 0.0],
            py_lam=[0.0, 0.0],
            py_trace_cmp={"prefix_match": 2, "sequence_ratio": 1.0, "py_events": 2, "daqp_events": 2},
            daqp_status="optimal",
            daqp_exit_flag=1,
            daqp_objective=-1.2,
            daqp_x=[1.0, 0.0],
            daqp_lam=[0.0, 0.0],
            thresholds=th,
            allow_primal_nonunique=True,
        )
        self.assertTrue(row["is_match"])
        self.assertNotIn("objective_mismatch", row["causes"])
        self.assertNotIn("x_inf_mismatch", row["causes"])

    def test_rank_causes(self) -> None:
        rows = [
            {"name": "a", "severity": 10.0, "causes": ["x_inf_mismatch", "objective_mismatch"]},
            {"name": "b", "severity": 20.0, "causes": ["x_inf_mismatch"]},
        ]
        ranked = rank_causes(rows)
        self.assertGreaterEqual(len(ranked), 2)
        self.assertEqual(ranked[0]["cause"], "x_inf_mismatch")
        self.assertEqual(ranked[0]["count"], 2)


if __name__ == "__main__":
    unittest.main()
