import unittest

from pyactive_set.trace_compare import (
    compare_normalized_traces,
    normalize_generic_trace,
    normalize_iteration_trace,
)
from pyactive_set.types import IterationTrace


class TraceCompareTests(unittest.TestCase):
    def test_normalization_from_iteration_trace(self) -> None:
        trace = [
            IterationTrace(
                iteration=1,
                mode="regular",
                action="add",
                objective=1.0,
                n_active=1,
                active_set=[3],
                added_constraint=3,
            )
        ]
        norm = normalize_iteration_trace(trace)
        self.assertEqual(len(norm), 1)
        self.assertEqual(norm[0].action, "add")
        self.assertEqual(norm[0].added, 3)

    def test_generic_trace_aliases(self) -> None:
        generic = [{"action": "remove", "mode": "singular", "remove_id": 4, "n_active": 2}]
        norm = normalize_generic_trace(generic)
        self.assertEqual(norm[0].removed, 4)
        self.assertEqual(norm[0].mode, "singular")

    def test_compare_reports_mismatch(self) -> None:
        py = normalize_generic_trace(
            [
                {"action": "add", "mode": "regular", "added_constraint": 1, "n_active": 1},
                {"action": "optimal", "mode": "regular", "n_active": 1},
            ]
        )
        daqp = normalize_generic_trace(
            [
                {"action": "add", "mode": "regular", "added_constraint": 1, "n_active": 1},
                {"action": "remove", "mode": "regular", "removed_constraint": 1, "n_active": 0},
            ]
        )
        cmp = compare_normalized_traces(py, daqp)
        self.assertEqual(cmp["prefix_match"], 1)
        self.assertEqual(cmp["indexed_match"], 1)
        self.assertGreater(len(cmp["mismatches"]), 0)


if __name__ == "__main__":
    unittest.main()
