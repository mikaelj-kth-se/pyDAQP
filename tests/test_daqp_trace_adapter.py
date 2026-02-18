import json
import tempfile
import unittest
from pathlib import Path

from pyactive_set.daqp_trace_adapter import build_fixture_payload, read_daqp_trace


class DaqpTraceAdapterTests(unittest.TestCase):
    def test_read_json_trace(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "trace.json"
            p.write_text(
                json.dumps(
                    {
                        "trace": [
                            {"action": "add", "mode": "regular", "add_id": 3, "n_active": 1},
                            {"action": "optimal", "mode": "regular", "n_active": 1},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            events = read_daqp_trace(p)
            self.assertEqual(len(events), 2)
            self.assertEqual(events[0]["added_constraint"], 3)

    def test_read_text_trace(self) -> None:
        text = "\n".join(
            [
                "it=1 mode=regular action=add n_active=1 add=0 rm=None",
                "it=2 mode=regular action=optimal n_active=1",
            ]
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "trace.txt"
            p.write_text(text, encoding="utf-8")
            events = read_daqp_trace(p)
            self.assertEqual(len(events), 2)
            self.assertEqual(events[0]["action"], "add")
            self.assertEqual(events[0]["added_constraint"], 0)

    def test_build_fixture_payload(self) -> None:
        fixture = build_fixture_payload(
            name="case",
            problem_data={"H": [[1.0]], "f": [0.0], "A": [[1.0]], "b": [1.0], "x0": [0.0]},
            trace_events=[{"action": "optimal", "mode": "regular", "n_active": 0}],
            status="optimal",
            exit_flag=1,
            min_prefix_match=1,
            min_sequence_ratio=0.95,
        )
        self.assertEqual(fixture["name"], "case")
        self.assertEqual(fixture["expected"]["exit_flag"], 1)
        self.assertEqual(fixture["expected"]["trace"][0]["action"], "optimal")


if __name__ == "__main__":
    unittest.main()
