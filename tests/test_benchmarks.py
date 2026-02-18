import tempfile
import unittest
from pathlib import Path

import numpy as np

from pyactive_set.benchmarks import (
    generate_hpipm_mpc_cases,
    generate_osqp_lasso_cases,
    generate_random_convex_cases,
    iter_maros_mat_cases,
    write_cases,
)


class BenchmarkGenerationTests(unittest.TestCase):
    def test_random_generation_and_write(self) -> None:
        cases = generate_random_convex_cases(count=3, n=4, m=6, seed=1)
        self.assertEqual(len(cases), 3)
        with tempfile.TemporaryDirectory() as td:
            out = write_cases(cases, Path(td))
            self.assertEqual(len(out), 3)
            self.assertTrue(all(p.exists() for p in out))

    def test_osqp_lasso_generation(self) -> None:
        cases = generate_osqp_lasso_cases(count=2, n_features=3, m_factor=4, seed=2)
        self.assertEqual(len(cases), 2)
        for c in cases:
            H = np.array(c.data["H"], dtype=float)
            self.assertEqual(H.shape[0], H.shape[1])
            self.assertGreater(H.shape[0], 0)

    def test_hpipm_mpc_generation(self) -> None:
        cases = generate_hpipm_mpc_cases(count=2, nx=3, nu=2, horizon=3, seed=3)
        self.assertEqual(len(cases), 2)
        for c in cases:
            self.assertIn("A", c.data)
            self.assertIn("xlower", c.data)
            self.assertIn("xupper", c.data)

    def test_maros_import_when_available(self) -> None:
        maros_dir = Path("/tmp/osqp_benchmarks/problem_classes/maros_meszaros_data")
        if not maros_dir.exists():
            self.skipTest("maros data dir not available")
        cases = iter_maros_mat_cases(root=maros_dir, max_cases=1, max_n=30, max_m=120)
        self.assertLessEqual(len(cases), 1)
        if cases:
            c = cases[0]
            self.assertIn("H", c.data)
            self.assertIn("A", c.data)
            self.assertIn("blower", c.data)
            self.assertIn("bupper", c.data)


if __name__ == "__main__":
    unittest.main()
