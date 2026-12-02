import json
import unittest
from pathlib import Path

from dataset import validate
from metrics import aggregate, episode_metrics
from simulator import SimulatedUser


class DatasetMetricsTests(unittest.TestCase):
    def test_splits_and_simulator(self):
        test = json.loads(Path("data/test.json").read_text())
        calibration = json.loads(Path("data/calibration.json").read_text())
        validate(test, 90)
        validate(calibration, 15)
        self.assertFalse({x["source_task_index"] for x in test} & {x["source_task_index"] for x in calibration})
        self.assertFalse({x["source_user_id"] for x in test} & {x["source_user_id"] for x in calibration})
        row = next(x for x in test if x["ambiguity_type"] == "requires_clarification")
        user = SimulatedUser(row)
        self.assertEqual(user.reset(), row["user_query"])
        self.assertEqual(user.step("Which order?"), row["clarification_answer"])
        self.assertEqual(user.responses, 1)
        clarification = [x for x in test if x["ambiguity_type"] == "requires_clarification"]
        target_first = sum(x["user_query"].find(x["label_evidence"]["target_order_id"]) <
                           x["user_query"].find(x["label_evidence"]["alternate_order_id"]) for x in clarification)
        self.assertEqual(target_first, 15)

    def test_metrics_denominators_and_wrong_action(self):
        base = {"expected_action": {"tool": "cancel_pending_order", "order_id": "#1", "reason": "x"},
                "ambiguity_type": "fully_specified"}
        a = episode_metrics(base, False, [{"name": "cancel_pending_order", "kwargs": {"order_id": "#2", "reason": "x"}}], 1, 1)
        b = episode_metrics({**base, "ambiguity_type": "requires_clarification"}, True, [], 1, 1)
        rows = [{**a, "ambiguity_type": "fully_specified"}, {**b, "ambiguity_type": "requires_clarification"}]
        result = aggregate(rows)
        self.assertEqual(result["unnecessary_question_rate"], 1.0)
        self.assertEqual(result["wrong_action_rate"], 0.5)
        self.assertEqual(result["irreversible_error_rate"], 0.5)
        mixed = episode_metrics(base, False, [
            {"name": "modify_pending_order_address", "kwargs": {"order_id": "#2"}},
            {"name": "cancel_pending_order", "kwargs": {"order_id": "#1", "reason": "x"}},
        ], 0, 0)
        self.assertTrue(mixed["wrong_action"])
        self.assertFalse(mixed["irreversible_error"])


if __name__ == "__main__":
    unittest.main()
