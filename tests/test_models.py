import json
import tempfile
import unittest
from pathlib import Path

from models import (DiskCache, Generation, ModelClient, ToolCall, UsageTracker, cache_key,
                    parse_tool_calls, to_anthropic, to_template_messages, with_retries)
from policies import (Action, Lookup, Question, Respond, USER_MESSAGE_TOOL_NAME,
                      base_system_prompt, generation_to_decision)

NAMES = ["get_order_details", "cancel_pending_order", USER_MESSAGE_TOOL_NAME]


class ParserTests(unittest.TestCase):
    def test_hermes_block(self):
        g = parse_tool_calls('<tool_call>\n{"name": "get_order_details", "arguments": '
                             '{"order_id": "#W1"}}\n</tool_call>', NAMES)
        self.assertIsNone(g.parse_error)
        self.assertEqual(g.tool_calls[0].name, "get_order_details")
        self.assertEqual(g.tool_calls[0].arguments, {"order_id": "#W1"})

    def test_unterminated_block_trailing_comma_and_string_args(self):
        g = parse_tool_calls('<tool_call>{"name": "cancel_pending_order", "arguments": '
                             '"{\\"order_id\\": \\"#W1\\", \\"reason\\": \\"no longer needed\\",}"}',
                             NAMES)
        self.assertIsNone(g.parse_error)
        self.assertEqual(g.tool_calls[0].arguments["reason"], "no longer needed")

    def test_single_quotes_fence_and_parameters_alias(self):
        g = parse_tool_calls("Sure.\n```json\n{'name': 'get_order_details', "
                             "'parameters': {'order_id': '#W1'}}\n```", NAMES)
        self.assertEqual(g.tool_calls[0].arguments, {"order_id": "#W1"})
        self.assertEqual(g.content, "Sure.")

    def test_plain_text_is_not_a_failure(self):
        g = parse_tool_calls("Which order do you mean?", NAMES)
        self.assertEqual(g.tool_calls, [])
        self.assertIsNone(g.parse_error)
        self.assertEqual(g.content, "Which order do you mean?")

    def test_garbage_and_unknown_tool_are_failures(self):
        self.assertIsNotNone(parse_tool_calls("<tool_call>{not json at all</tool_call>", NAMES).parse_error)
        g = parse_tool_calls('<tool_call>{"name": "delete_db", "arguments": {}}</tool_call>', NAMES)
        self.assertEqual(g.tool_calls, [])
        self.assertIn("unknown tool", g.parse_error)


class FakeClient(ModelClient):
    engine = "fake"

    def __init__(self, tmp, fail_times=0):
        super().__init__({"key": "fake", "model": "fake-1", "max_retries": 3,
                          "retry_base_delay_s": 0.0, "retry_max_delay_s": 0.0,
                          "pricing": {"input": 1.0, "output": 2.0}},
                         tracker=UsageTracker(Path(tmp) / "logs"), cache=DiskCache(Path(tmp) / "c"))
        self.retryable = (ConnectionError,)
        self.fail_times, self.calls = fail_times, 0

    def _generate_uncached(self, messages, tools, temperature, n, seed):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise ConnectionError("transient")
        gens = [Generation(content=None, tool_calls=[], raw_text="<tool_call>{bad",
                           parse_error="bad")] + [Generation(content="hi", tool_calls=[], raw_text="hi")] * (n - 1)
        return gens, {"input_tokens": 1000, "output_tokens": 500}


class ClientTests(unittest.TestCase):
    def test_cache_retry_cost_and_parse_logging(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = FakeClient(tmp, fail_times=2)
            msgs = [{"role": "user", "content": "hello"}]
            first = client.generate(msgs, None, temperature=0.7, n=2, seed=1)
            again = client.generate(msgs, None, temperature=0.7, n=2, seed=1)
            other_seed = client.generate(msgs, None, temperature=0.7, n=2, seed=2)
            self.assertEqual([g.to_dict() for g in first], [g.to_dict() for g in again])
            self.assertEqual(client.calls, 4)  # 2 failures + 1 success + 1 for the new seed
            recs = client.tracker.records
            self.assertEqual([r.cached for r in recs], [False, True, False])
            self.assertEqual(recs[0].retries, 2)
            self.assertAlmostEqual(recs[0].cost_usd, (1000 * 1 + 500 * 2) / 1e6)
            self.assertEqual(recs[1].cost_usd, 0.0)
            self.assertEqual(client.tracker.parse_failures, 3)  # counted on hits too
            logged = (Path(tmp) / "logs" / "parse_failures.jsonl").read_text().splitlines()
            self.assertEqual(len(logged), 2)  # one per live call

    def test_key_covers_every_field(self):
        base = ({"model": "m"}, [{"role": "user", "content": "x"}], [], 0.0, 0, 1)
        variants = [({"model": "m2"},) + base[1:], base[:1] + ([{"role": "user", "content": "y"}],) + base[2:],
                    base[:2] + ([{"type": "function"}],) + base[3:], base[:3] + (0.7,) + base[4:],
                    base[:4] + (1,) + base[5:], base[:5] + (5,)]
        keys = {cache_key(*v) for v in variants} | {cache_key(*base)}
        self.assertEqual(len(keys), 7)

    def test_retry_gives_up(self):
        with self.assertRaises(ConnectionError):
            with_retries(lambda: (_ for _ in ()).throw(ConnectionError()), retryable=(ConnectionError,),
                         max_retries=2, base_delay=0, max_delay=0)


TRANSCRIPT = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "cancel my order"},
    {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function",
     "function": {"name": "get_order_details", "arguments": json.dumps({"order_id": "#W1"})}}]},
    {"role": "tool", "tool_call_id": "call_1", "name": "get_order_details", "content": "{}"},
    {"role": "assistant", "content": "Which order?"},
    {"role": "user", "content": "#W1"},
]


class ConversionTests(unittest.TestCase):
    def test_anthropic_conversion(self):
        system, msgs = to_anthropic(TRANSCRIPT)
        self.assertEqual(system, "sys")
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant", "user", "assistant", "user"])
        self.assertEqual(msgs[1]["content"][0], {"type": "tool_use", "id": "call_1",
                                                 "name": "get_order_details", "input": {"order_id": "#W1"}})
        self.assertEqual(msgs[2]["content"][0]["tool_use_id"], "call_1")

    def test_template_messages_use_dict_arguments(self):
        out = to_template_messages(TRANSCRIPT)
        self.assertEqual(out[2]["tool_calls"][0]["function"]["arguments"], {"order_id": "#W1"})
        self.assertEqual(out[2]["content"], "")
        self.assertIsInstance(TRANSCRIPT[2]["tool_calls"][0]["function"]["arguments"], str)


class DecisionMappingTests(unittest.TestCase):
    def gen(self, name, **args):
        return Generation(content=None, tool_calls=[ToolCall(name, args)], raw_text="")

    def test_mapping(self):
        self.assertEqual(generation_to_decision(self.gen(USER_MESSAGE_TOOL_NAME, message_type="clarifying_question",
                                                          content="Which?"))[0], Question("Which?"))
        self.assertEqual(generation_to_decision(self.gen(USER_MESSAGE_TOOL_NAME, message_type="response",
                                                          content="Done"))[0], Respond("Done"))
        self.assertIsInstance(generation_to_decision(self.gen("cancel_pending_order", order_id="#1"))[0], Action)
        self.assertIsInstance(generation_to_decision(self.gen("get_order_details", order_id="#1"))[0], Lookup)
        self.assertEqual(generation_to_decision(Generation("hi?", [], "hi?")), (Respond("hi?"), "unstructured"))
        self.assertEqual(generation_to_decision(self.gen("nope"))[1], "unknown_tool:nope")

    def test_system_prompt_drops_confirmation_rule(self):
        prompt = base_system_prompt()
        self.assertNotIn("obtain explicit user confirmation (yes)", prompt)
        self.assertIn("message_user", prompt)


if __name__ == "__main__":
    unittest.main()


class ScriptedOpenClient(ModelClient):
    """Replays raw Qwen-style completions through the real parser (no cache writes)."""

    engine = "scripted"

    def __init__(self, tmp, script):
        super().__init__({"key": "scripted", "model": "scripted"},
                         tracker=UsageTracker(Path(tmp) / "logs"), cache=DiskCache(Path(tmp) / "c"))
        self.script, self.seen = list(script), []

    def _generate_uncached(self, messages, tools, temperature, n, seed):
        self.seen.append(messages)
        names = [t["function"]["name"] for t in tools]
        return [parse_tool_calls(self.script.pop(0), names)], {"input_tokens": 0, "output_tokens": 0}


class EndToEndTests(unittest.TestCase):
    def test_clarification_episode_through_parser_policy_and_tau_bench(self):
        from evaluate import run_episode
        from policies import PlaceholderPolicy

        row = next(x for x in json.loads(Path("data/test.json").read_text())
                   if x["ambiguity_type"] == "requires_clarification"
                   and x["expected_action"]["tool"] == "cancel_pending_order")
        exp = {k: v for k, v in row["expected_action"].items() if k != "tool"}
        call = lambda name, args: "<tool_call>" + json.dumps({"name": name, "arguments": args}) + "</tool_call>"
        script = [
            call("find_user_id_by_name_zip", {"first_name": "x", "last_name": "y", "zip": "0"}),
            call("message_user", {"message_type": "clarifying_question", "content": "Which order, and what change?"}),
            call("cancel_pending_order", exp),
            call("message_user", {"message_type": "response", "content": "Cancelled."}),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            client = ScriptedOpenClient(tmp, script)
            result = run_episode(row, PlaceholderPolicy(), client)
            self.assertTrue(result["task_success"])
            self.assertTrue(result["clarification"])
            self.assertEqual(result["user_turns"], 1)
            self.assertEqual([d["type"] for d in result["decisions"]], ["lookup", "ask", "action", "respond"])
            self.assertEqual(client.seen[-1][0]["role"], "system")
            to_anthropic(client.seen[-1])  # final transcript converts cleanly
            to_template_messages(client.seen[-1])
