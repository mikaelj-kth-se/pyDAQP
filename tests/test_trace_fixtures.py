import json
import unittest
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from pyactive_set import ActiveSetSolver, QPProblem, SolverOptions
from pyactive_set.trace_compare import (
    compare_normalized_traces,
    normalize_generic_trace,
    normalize_iteration_trace,
)


class TraceFixtureConformanceTests(unittest.TestCase):
    def test_trace_fixtures(self) -> None:
        fixture_dir = Path("tests/fixtures/trace_cases")
        files = sorted(fixture_dir.glob("*.json"))
        self.assertGreater(len(files), 0)
        for path in files:
            with self.subTest(fixture=path.name):
                data = json.loads(path.read_text(encoding="utf-8"))
                problem, x0, ws0, options = self._parse_case(data)
                options.enable_trace = True
                res = ActiveSetSolver(options=options).solve(problem, x0=x0, ws0=ws0)

                expected = data["expected"]
                self.assertEqual(res.status, expected["status"])
                self.assertEqual(res.exit_flag, int(expected["exit_flag"]))

                py_norm = normalize_iteration_trace(res.trace)
                expected_norm = normalize_generic_trace(expected["trace"])
                if expected.get("ignore_ids", False):
                    py_norm = [
                        type(ev)(
                            action=ev.action,
                            mode=ev.mode,
                            added=None,
                            removed=None,
                            n_active=ev.n_active,
                        )
                        for ev in py_norm
                    ]
                    expected_norm = [
                        type(ev)(
                            action=ev.action,
                            mode=ev.mode,
                            added=None,
                            removed=None,
                            n_active=ev.n_active,
                        )
                        for ev in expected_norm
                    ]
                cmp = compare_normalized_traces(py_norm, expected_norm)
                self.assertGreaterEqual(cmp["prefix_match"], int(expected["min_prefix_match"]))
                self.assertGreaterEqual(cmp["sequence_ratio"], float(expected["min_sequence_ratio"]))

    def _parse_case(
        self, data: Dict[str, Any]
    ) -> tuple[QPProblem, Optional[np.ndarray], Optional[list[int]], SolverOptions]:
        prob = data["problem"]
        H = np.array(prob["H"], dtype=float)
        f = np.array(prob["f"], dtype=float)
        kwargs: Dict[str, Any] = {}
        for key in ("A", "b", "blower", "bupper", "xlower", "xupper"):
            if key in prob and prob[key] is not None:
                kwargs[key] = np.array(prob[key], dtype=float)
        qp = QPProblem(H=H, f=f, **kwargs)
        x0 = np.array(data["x0"], dtype=float) if "x0" in data and data["x0"] is not None else None
        ws0_raw = data.get("ws0")
        ws0 = [int(v) for v in ws0_raw] if ws0_raw is not None else None
        opts = SolverOptions(**data.get("options", {}))
        return qp, x0, ws0, opts


if __name__ == "__main__":
    unittest.main()
