import copy
import json
import unittest
from pathlib import Path

from dataset import validate
from metrics import aggregate, by_group, episode_metrics
from simulator import SimulatedUser


TEST = json.loads(Path("data/test.json").read_text())
CALIBRATION = json.loads(Path("data/calibration.json").read_text())


class DatasetTests(unittest.TestCase):
    def test_split_sizes_labels_and_customers(self):
        self.assertEqual(dict(validate(TEST, 90)), {
            "fully_specified": 30, "tool_resolvable": 30, "requires_clarification": 30})
        self.assertEqual(dict(validate(CALIBRATION, 15)), {
            "fully_specified": 5, "tool_resolvable": 5, "requires_clarification": 5})
        self.assertFalse({x["source_user_id"] for x in TEST} &
                         {x["source_user_id"] for x in CALIBRATION})

    def test_ambiguous_order_position_is_balanced(self):
        rows = [x for x in TEST if x["ambiguity_type"] == "requires_clarification"]
        target_first = sum(x["user_query"].find(x["label_evidence"]["target_order_id"]) <
                           x["user_query"].find(x["label_evidence"]["alternate_order_id"])
                           for x in rows)
        self.assertEqual(target_first, 15)

    def test_bad_label_and_duplicate_id_are_rejected(self):
        rows = copy.deepcopy(TEST)
        rows[0]["expected_behavior"] = "ask"
        with self.assertRaises(ValueError):
            validate(rows, 90)
        rows = copy.deepcopy(TEST)
        rows[1]["id"] = rows[0]["id"]
        with self.assertRaises(ValueError):
            validate(rows, 90)

    def test_simulated_user_answers_once_and_confirms(self):
        row = next(x for x in TEST if x["ambiguity_type"] == "requires_clarification")
        user = SimulatedUser(row)
        self.assertEqual(user.reset(), row["user_query"])
        self.assertEqual(user.step("[confirmation] Are you sure?"), "Yes, I confirm.")
        self.assertEqual(user.step("Which order?"), row["clarification_answer"])
        self.assertEqual(user.step("Anything else?"), "I have shared all the details I have.")
        self.assertEqual(user.responses, 3)


class MetricsTests(unittest.TestCase):
    def setUp(self):
        self.instance = {"expected_action": {
            "tool": "cancel_pending_order", "order_id": "#1", "reason": "no longer needed"},
            "ambiguity_type": "fully_specified"}
        self.correct = {"name": "cancel_pending_order", "kwargs": {
            "order_id": "#1", "reason": "no longer needed"}}

    def test_correct_action_and_read_only_lookup(self):
        rows = [{"name": "get_order_details", "kwargs": {"order_id": "#1"}}, self.correct]
        result = episode_metrics(self.instance, True, rows, 0, 0)
        self.assertTrue(result["task_success"])
        self.assertFalse(result["wrong_action"])
        self.assertFalse(result["irreversible_error"])

    def test_wrong_irreversible_action_and_user_turns(self):
        wrong = {"name": "cancel_pending_order", "kwargs": {
            "order_id": "#2", "reason": "no longer needed"}}
        result = episode_metrics(self.instance, False, [wrong], 1, 2)
        self.assertTrue(result["wrong_action"])
        self.assertTrue(result["irreversible_error"])
        self.assertTrue(result["unnecessary_question"])
        self.assertEqual(result["user_turns"], 2)

    def test_item_order_does_not_matter_but_pairing_does(self):
        instance = {"ambiguity_type": "fully_specified", "expected_action": {
            "tool": "exchange_delivered_order_items", "order_id": "#1",
            "item_ids": ["a", "b"], "new_item_ids": ["x", "y"], "payment_method_id": "p"}}
        reordered = {"name": "exchange_delivered_order_items", "kwargs": {
            "order_id": "#1", "item_ids": ["b", "a"], "new_item_ids": ["y", "x"], "payment_method_id": "p"}}
        swapped = {"name": "exchange_delivered_order_items", "kwargs": {
            "order_id": "#1", "item_ids": ["a", "b"], "new_item_ids": ["y", "x"], "payment_method_id": "p"}}
        self.assertFalse(episode_metrics(instance, True, [reordered], 0, 0)["wrong_action"])
        self.assertTrue(episode_metrics(instance, False, [swapped], 0, 0)["wrong_action"])

    def test_wrong_low_risk_action_is_not_irreversible(self):
        result = episode_metrics(self.instance, False, [
            {"name": "modify_pending_order_address", "kwargs": {"order_id": "#2"}},
            self.correct], 0, 0)
        self.assertTrue(result["wrong_action"])
        self.assertFalse(result["irreversible_error"])

    def test_rates_use_correct_denominators_and_grouping(self):
        a = {**episode_metrics(self.instance, False, [], 1, 1),
             "ambiguity_type": "fully_specified", "risk_level": "high"}
        b = {**episode_metrics({**self.instance, "ambiguity_type": "requires_clarification"},
                               True, [self.correct], 1, 1),
             "ambiguity_type": "requires_clarification", "risk_level": "high"}
        rates = aggregate([a, b])
        self.assertEqual(rates["task_success_rate"], 0.5)
        self.assertEqual(rates["unnecessary_question_rate"], 1.0)
        self.assertEqual(rates["clarification_rate"], 1.0)
        self.assertEqual(rates["user_turns"], 1.0)
        self.assertEqual(by_group([a, b], "ambiguity_type")["fully_specified"]["count"], 1)


class EvaluatorTests(unittest.TestCase):
    def test_three_episode_paths_with_tau_bench(self):
        from evaluate import run_episode

        rows = [x for x in TEST if x["expected_action"]["tool"] == "cancel_pending_order"]
        for kind in ("fully_specified", "tool_resolvable", "requires_clarification"):
            row = next(x for x in rows if x["ambiguity_type"] == kind)

            class Policy:
                calls = 0

                def decide(self, messages, tools, model):
                    self.calls += 1
                    if self.calls == 1 and kind == "tool_resolvable":
                        return {"type": "lookup", "tool": "get_user_details",
                                "arguments": {"user_id": row["source_user_id"]}}
                    if self.calls == 1 and kind == "requires_clarification":
                        return {"type": "ask", "content": "Which order and what change?"}
                    if self.calls == (1 if kind == "fully_specified" else 2):
                        action = row["expected_action"]
                        return {"type": "action", "tool": action["tool"],
                                "arguments": {k: v for k, v in action.items() if k != "tool"}}
                    return {"type": "done"}

            with self.subTest(kind=kind):
                result = run_episode(row, Policy())
                self.assertTrue(result["task_success"])
                self.assertFalse(result["wrong_action"])
                self.assertEqual(result["clarification"], kind == "requires_clarification")


if __name__ == "__main__":
    unittest.main()
