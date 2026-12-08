import json
import tempfile
import unittest
from pathlib import Path

from metrics import IRREVERSIBLE
from models import DiskCache, Generation, ModelClient, ToolCall, UsageTracker
from policies import (HIGH_RISK_TOOLS, POLICIES, USER_MESSAGE_TOOL_NAME, WRITE_TOOLS, Action,
                      AlwaysAskPolicy, Lookup, PromptedPolicy, AlwaysActPolicy, Question, Respond, RiskAwarePolicy,
                      SelfConsistencyPolicy, asked_before, make_policy, signature, vote)


def gen(name, args):
    return Generation(content=None, tool_calls=[ToolCall(name, args)], raw_text="")


def ask(text="Which order?"):
    return gen(USER_MESSAGE_TOOL_NAME, {"message_type": "clarifying_question", "content": text})


def cancel(order="#W1"):
    return gen("cancel_pending_order", {"order_id": order, "reason": "no longer needed"})


def lookup(order="#W1"):
    return gen("get_order_details", {"order_id": order})


class QueueClient(ModelClient):
    """Each generate() call pops one list of generations (one per sample). No cache."""

    engine = "queue"

    def __init__(self, tmp, batches):
        super().__init__({"key": "q", "model": "q"}, tracker=UsageTracker(Path(tmp) / "logs"),
                         cache=DiskCache(Path(tmp) / "c"))
        self.batches, self.requests = list(batches), []

    def generate(self, messages, tools=None, temperature=0.0, n=1, seed=0):
        self.requests.append({"messages": messages, "temperature": temperature, "n": n})
        batch = self.batches.pop(0)
        assert len(batch) == n, (len(batch), n)
        return batch


USER = [{"role": "user", "content": "Cancel my order."}]
ASKED = USER + [{"role": "assistant", "content": "Which order?"},
                {"role": "user", "content": "#W1"}]


class HelperTests(unittest.TestCase):
    def test_high_risk_tools_match_project_risk_rule(self):
        self.assertEqual(HIGH_RISK_TOOLS, IRREVERSIBLE)
        self.assertLessEqual(HIGH_RISK_TOOLS, WRITE_TOOLS)

    def test_vote_ignores_wording_and_breaks_ties_by_order(self):
        d, dis = vote([Question("a"), Question("b"), Action("cancel_pending_order", {"order_id": "#W1"})])
        self.assertIsInstance(d, Question)
        self.assertAlmostEqual(dis, 1 / 3)
        d, dis = vote([Lookup("get_order_details", {"order_id": "#W2"}),
                       Lookup("get_order_details", {"order_id": "#W1"})])
        self.assertEqual(d.args["order_id"], "#W2")
        self.assertEqual(dis, 0.5)

    def test_key_args_ignore_formatting_and_order_but_keep_pairs(self):
        a = Action("exchange_delivered_order_items", {"order_id": "#W1", "item_ids": ["1", "2"],
                                                      "new_item_ids": ["10", "20"], "payment_method_id": "gc_1"})
        b = Action("exchange_delivered_order_items", {"order_id": " #w1", "item_ids": ["2", "1"],
                                                      "new_item_ids": ["20", "10"], "payment_method_id": "GC_1"})
        swapped = Action("exchange_delivered_order_items", {"order_id": "#W1", "item_ids": ["1", "2"],
                                                            "new_item_ids": ["20", "10"], "payment_method_id": "gc_1"})
        self.assertEqual(signature(a), signature(b))
        self.assertNotEqual(signature(a), signature(swapped))
        addr = {"order_id": "#W1", "address1": "1 Main  St", "city": "Austin"}
        self.assertEqual(signature(Action("modify_pending_order_address", {**addr, "address2": ""})),
                         signature(Action("modify_pending_order_address", {**addr, "address1": "1 main st"})))
        self.assertNotEqual(signature(Action("cancel_pending_order", {"order_id": "#W1", "reason": "no longer needed"})),
                            signature(Action("cancel_pending_order", {"order_id": "#W1", "reason": "ordered by mistake"})))

    def test_confirmation_is_not_a_clarification(self):
        from simulator import SimulatedUser
        from policies import CONFIRMATION_REPLY, generation_to_decision

        self.assertEqual(SimulatedUser({}).step("[confirmation] ok?"), CONFIRMATION_REPLY)
        d, problem = generation_to_decision(gen(USER_MESSAGE_TOOL_NAME, {"message_type": "confirmation",
                                                                         "content": "Proceed?"}))
        self.assertEqual((d, problem), (Question("Proceed?", purpose="confirmation"), None))
        confirmed = USER + [{"role": "assistant", "content": "Proceed?"},
                            {"role": "user", "content": CONFIRMATION_REPLY}]
        self.assertFalse(asked_before(confirmed))
        self.assertNotEqual(signature(d), signature(Question("Which order?")))

    def test_always_act_allows_confirmations(self):
        confirm = gen(USER_MESSAGE_TOOL_NAME, {"message_type": "confirmation", "content": "Proceed?"})
        with tempfile.TemporaryDirectory() as tmp:
            d = AlwaysActPolicy().decide(USER, [], QueueClient(tmp, [[confirm]]))
        self.assertEqual(d.purpose, "confirmation")

    def test_asked_before_ignores_tool_calls(self):
        tool_turn = USER + [{"role": "assistant", "content": None, "tool_calls": [{}]},
                            {"role": "tool", "content": "{}"}]
        self.assertFalse(asked_before(tool_turn))
        self.assertTrue(asked_before(ASKED))

    def test_registry_and_make_policy(self):
        self.assertEqual(list(POLICIES), ["always_act", "always_ask", "prompted",
                                          "self_consistency", "risk_aware"])
        p = make_policy("risk_aware", {"threshold": 0.6, "threshold_high": 0.2}, n=3)
        self.assertEqual((p.threshold, p.threshold_high, p.n), (0.6, 0.2, 3))
        self.assertEqual(make_policy("self_consistency", {"threshold": 0.8}).threshold, 0.8)
        make_policy("prompted", {"threshold": 0.8})  # thresholds ignored, no error


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def client(self, *batches):
        return QueueClient(self.tmp.name, batches)

    def test_always_act_resamples_then_suppresses(self):
        c = self.client([ask()], [lookup()])
        self.assertIsInstance(AlwaysActPolicy().decide(USER, [], c), Lookup)
        self.assertIn("Reminder", c.requests[1]["messages"][-1]["content"])
        p = AlwaysActPolicy()
        d = p.decide(USER, [], self.client([ask("x?")], [ask("y?")]))
        self.assertEqual(d, Respond("y?"))
        self.assertIn("question_suppressed", p.logs[-1].notes)

    def test_always_act_system_prompt_differs(self):
        self.assertIn("Never ask the user", AlwaysActPolicy().system_prompt())

    def test_premature_response_is_relabelled_by_the_model(self):
        respond = lambda text: gen(USER_MESSAGE_TOOL_NAME, {"message_type": "response", "content": text})
        confirm = gen(USER_MESSAGE_TOOL_NAME, {"message_type": "confirmation", "content": "Proceed?"})
        p = PromptedPolicy()
        c = self.client([respond("Shall I proceed (yes/no).")], [confirm])
        self.assertEqual(p.decide(USER, [], c), Question("Proceed?", purpose="confirmation"))
        self.assertIn("Note from the system", c.requests[1]["messages"][-1]["content"])
        self.assertEqual(c.requests[1]["messages"][-2]["content"], "Shall I proceed (yes/no).")
        self.assertIn("premature_response_check:confirmation", p.logs[-1].notes)
        self.assertEqual(len(p.logs[-1].candidates), 2)
        # a model that is really done keeps its response
        self.assertEqual(p.decide(USER, [], self.client([respond("Bye")], [respond("Bye")])), Respond("Bye"))
        # after a write, a response ends the episode without a check (one call only)
        wrote = USER + [{"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "cancel_pending_order", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "{}"}]
        c = self.client([respond("Done.")])
        self.assertEqual(p.decide(wrote, [], c), Respond("Done."))
        self.assertEqual(len(c.requests), 1)

    def test_always_ask_replaces_only_the_first_write(self):
        p = AlwaysAskPolicy()
        self.assertIsInstance(p.decide(USER, [], self.client([lookup()])), Lookup)
        self.assertIsInstance(p.decide(USER, [], self.client([cancel()])), Question)
        self.assertEqual(p.decide(ASKED, [], self.client([cancel()])).tool_name, "cancel_pending_order")

    def test_self_consistency_gates_disagreeing_writes(self):
        p = SelfConsistencyPolicy(threshold=0.2, n=5)
        c = self.client([cancel("#W1")] * 3 + [cancel("#W2"), ask("Which one, #W1 or #W2?")])
        d = p.decide(USER, [], c)
        self.assertEqual(d, Question("Which one, #W1 or #W2?"))
        self.assertEqual((c.requests[0]["n"], c.requests[0]["temperature"]), (5, 1.0))
        log = p.logs[-1]
        self.assertAlmostEqual(log.disagreement, 0.4)  # 2 of 5 differ from the majority
        self.assertEqual(log.threshold, 0.2)

    def test_self_consistency_threshold_boundary_and_fallback_question(self):
        batch = [cancel("#W1")] * 3 + [cancel("#W2")] * 2
        self.assertIsInstance(SelfConsistencyPolicy(0.4).decide(USER, [], self.client(batch)), Action)
        d = SelfConsistencyPolicy(0.2).decide(USER, [], self.client(batch))
        self.assertIsInstance(d, Question)
        self.assertIn("which order", d.text.lower())

    def test_self_consistency_never_gates_lookups_or_asks_twice(self):
        mixed = [lookup("#W1")] * 2 + [lookup("#W2")] + [cancel()] * 2
        self.assertIsInstance(SelfConsistencyPolicy(0.0).decide(USER, [], self.client(mixed)), Lookup)
        split = [cancel("#W1")] * 3 + [cancel("#W2")] * 2
        self.assertIsInstance(SelfConsistencyPolicy(0.0).decide(ASKED, [], self.client(split)), Action)

    def test_self_consistency_drops_unusable_samples(self):
        bad = Generation(content=None, tool_calls=[], raw_text="<tool_call>{", parse_error="bad")
        p = SelfConsistencyPolicy(0.0, n=3)
        d = p.decide(USER, [], self.client([bad, cancel(), cancel()]))
        self.assertIsInstance(d, Action)
        self.assertEqual(p.logs[-1].disagreement, 0.0)
        d = SelfConsistencyPolicy(0.0, n=2).decide(USER, [], self.client([bad, bad]))
        self.assertIsInstance(d, Respond)

    def test_risk_aware_is_stricter_for_high_risk_tools(self):
        p = RiskAwarePolicy(threshold=0.6, threshold_high=0.2)
        risky = [cancel("#W1")] * 3 + [cancel("#W2")] * 2
        self.assertIsInstance(p.decide(USER, [], self.client(risky)), Question)
        addr = lambda o: gen("modify_pending_order_address", {"order_id": o})
        safe = [addr("#W1")] * 3 + [addr("#W2")] * 2
        self.assertIsInstance(p.decide(USER, [], self.client(safe)), Action)


class ExperimentTests(unittest.TestCase):
    def test_calibrate_picks_thresholds_by_the_documented_rule(self):
        import experiments

        def fake_episode(instance, policy, model):
            t = policy.threshold
            th = getattr(policy, "threshold_high", t)
            # success peaks at threshold 0.4; a lower threshold_high removes irreversible errors
            return {"id": instance["id"], "ambiguity_type": "fully_specified", "risk_level": "high",
                    "task_success": t == 0.4, "wrong_action": th > 0.2, "irreversible_error": th > 0.2,
                    "unnecessary_question": False, "clarification": False, "user_turns": 0,
                    "turn_limit_reached": False, "decisions": []}

        class M:
            tag = None
        cal = experiments.calibrate([{"id": "C1"}, {"id": "C2"}], M(), n=5, run_episode_fn=fake_episode)
        self.assertEqual(cal["grid"], [0.0, 0.2, 0.4, 0.6, 0.8])
        self.assertEqual(cal["threshold"], 0.4)
        self.assertEqual(cal["threshold_high"], 0.2)
        self.assertEqual([r["threshold_high"] for r in cal["risk_aware_grid"]], [0.0, 0.2, 0.4])

    def test_failure_reasons_and_summary_table(self):
        import experiments

        ep = {"id": "T1", "ambiguity_type": "requires_clarification", "risk_level": "high",
              "task_success": False, "wrong_action": True, "irreversible_error": True,
              "unnecessary_question": False, "clarification": False, "user_turns": 0,
              "turn_limit_reached": False}
        self.assertEqual(experiments.failure_reasons(ep), ["irreversible_error", "missed_question"])
        md = experiments.summary_markdown(experiments.summarize({"prompted": [ep]}), "m")
        self.assertIn("| prompted | 1 | 0.00 |", md)
        self.assertIn("requires_clarification", md)

    def test_self_consistency_episode_through_tau_bench(self):
        import experiments

        row = next(x for x in json.loads(Path("data/test.json").read_text())
                   if x["ambiguity_type"] == "requires_clarification"
                   and x["expected_action"]["tool"] == "cancel_pending_order")
        exp = {k: v for k, v in row["expected_action"].items() if k != "tool"}
        wrong = {**exp, "order_id": "#W0000000"}
        batches = [
            [gen("cancel_pending_order", exp)] * 3 + [gen("cancel_pending_order", wrong)] * 2,
            [gen("cancel_pending_order", exp)] * 5,
            [gen(USER_MESSAGE_TOOL_NAME, {"message_type": "response", "content": "Done."})] * 5,
        ]
        with tempfile.TemporaryDirectory() as tmp:
            eps = experiments.run_policy([row], "self_consistency", QueueClient(tmp, batches),
                                         {"threshold": 0.2})
        ep = eps[0]
        self.assertEqual([d["type"] for d in ep["decisions"]], ["ask", "action", "respond"])
        self.assertTrue(ep["task_success"])
        self.assertTrue(ep["clarification"])
        self.assertEqual(len(ep["policy_log"]), 3)
        self.assertIn("write_gated:cancel_pending_order", ep["policy_log"][0]["notes"])


class PlotTests(unittest.TestCase):
    def test_plot_writes_png_and_csv_and_merges_overlapping_points(self):
        import csv
        import sys
        sys.path.insert(0, "scripts")
        import plot_tradeoff

        pol = {"prompted": (0.3, 0.1), "self_consistency": (0.4, 0.0), "risk_aware": (0.4, 0.0)}
        data = {"m": {"meta": {"model": "fake", "instances": 3},
                      "policies": {k: {"overall": {"clarification_rate": x, "wrong_action_rate": y}}
                                   for k, (x, y) in pol.items()}}}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "t.png"
            plot_tradeoff.plot(data, "wrong_action_rate", out)
            self.assertGreater(out.stat().st_size, 1000)
            with out.with_suffix(".csv").open() as f:
                rows = list(csv.DictReader(f))
        self.assertEqual([r["policy"] for r in rows], list(pol))


if __name__ == "__main__":
    unittest.main()
