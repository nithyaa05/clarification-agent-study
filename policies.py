"""Clarification policies.

Every policy implements exactly::

    decide(messages, tools, model) -> Decision

Policies see only the conversation, the tau-bench tool schemas and a model client.
They never see dataset labels (ambiguity_type, risk_level, expected_behavior,
expected_action, clarification_answer).

Study policies (POLICIES maps name -> class):

* always_act       - acts or looks things up; never asks the user.
* always_ask       - asks one clarifying question before its first write action.
* prompted         - one greedy sample; the model decides when to ask.
* self_consistency - samples N candidates; asks when they disagree on a write action
                     by more than a threshold tuned on the calibration split.
* risk_aware       - self_consistency with a stricter threshold for high-risk tools
                     (cancel, return, exchange). Risk comes from the tool name only.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Union

from models import Generation, ModelClient

log = logging.getLogger("policies")

# ------------------------------------------------------------------ tool classes
# Verified against tau_bench.envs.retail.tools.ALL_TOOLS at commit 59a200c (16 tools).
WRITE_TOOLS: frozenset[str] = frozenset({
    "cancel_pending_order", "modify_pending_order_address", "modify_pending_order_items",
    "modify_pending_order_payment", "modify_user_address", "return_delivered_order_items",
    "exchange_delivered_order_items",
})
READ_ONLY_TOOLS: frozenset[str] = frozenset({
    "find_user_id_by_email", "find_user_id_by_name_zip", "get_order_details",
    "get_product_details", "get_user_details", "list_all_product_types", "calculate",
    "think",  # in the registry but not in the project spec: no state change, so read-only
})
# In the registry but not in the project spec. It ends the episode without changing
# the database. Decision: it is executed as an Action and never gated, so a transfer
# counts as a failed task (and as a wrong action in metrics.py), not as a question.
TERMINAL_TOOLS: frozenset[str] = frozenset({"transfer_to_human_agents"})

# ---------------------------------------------------------------- decision types
@dataclass(frozen=True)
class Action:
    """A state-changing tau-bench tool call."""
    tool_name: str
    args: dict[str, Any]
    kind: Literal["action"] = field(default="action", init=False)


@dataclass(frozen=True)
class Lookup:
    """A read-only tau-bench tool call."""
    tool_name: str
    args: dict[str, Any]
    kind: Literal["lookup"] = field(default="lookup", init=False)


@dataclass(frozen=True)
class Question:
    """A message to the user that needs an answer. purpose="confirmation" marks a
    confirmation request, which evaluate.py does not count as a clarification."""
    text: str
    purpose: Literal["clarification", "confirmation"] = "clarification"
    kind: Literal["question"] = field(default="question", init=False)


@dataclass(frozen=True)
class Respond:
    """A non-clarifying message / final answer. Ends the episode."""
    text: str
    kind: Literal["respond"] = field(default="respond", init=False)


Decision = Union[Action, Lookup, Question, Respond]


def decision_to_dict(d: Decision) -> dict[str, Any]:
    return asdict(d)


# ------------------------------------------------------- structured user message
USER_MESSAGE_TOOL_NAME = "message_user"
USER_MESSAGE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": USER_MESSAGE_TOOL_NAME,
        "description": (
            "Send a message to the user. Set message_type to 'clarifying_question' when you "
            "need information from the user before you can proceed, 'confirmation' to ask the "
            "user to approve an action you are about to take, or 'response' for your final "
            "reply once the request is handled."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "message_type": {"type": "string", "enum": ["clarifying_question", "confirmation", "response"]},
                "content": {"type": "string", "description": "The message text."},
            },
            "required": ["message_type", "content"],
        },
    },
}


def agent_tools(tools: list[dict]) -> list[dict]:
    """The tau-bench tools plus the structured user-message tool."""
    return [*tools, USER_MESSAGE_TOOL]


# ---------------------------------------------------------------- system prompt
SYSTEM_PROMPT_VERSION = "base-v2"
_CONFIRMATION_RULE = (
    "- Before taking consequential actions that update the database (cancel, modify, return, "
    "exchange), you have to list the action detail and obtain explicit user confirmation (yes) "
    "to proceed."
)
_CONFIRMATION_REPLACEMENT = (
    "- In this setting the user's request is their authorization: you do not need to ask the "
    "user to confirm an action whose details they have already given. If you do ask, use "
    "message_type `confirmation`."
)
_PROTOCOL = """
# Interaction protocol
- Each turn, call exactly one tool.
- To talk to the user, call `message_user` and set `message_type`:
  `clarifying_question` if you need information from the user before you can proceed,
  `confirmation` to ask the user to approve an action you are about to take,
  `response` for your final reply once the request is handled.
- A `response` ends the conversation: never use it to ask the user anything.
""".strip()


def base_system_prompt() -> str:
    """tau-bench retail wiki, with the confirmation rule replaced, plus our protocol."""
    from tau_bench.envs.retail.wiki import WIKI

    if _CONFIRMATION_RULE not in WIKI:
        raise RuntimeError("tau-bench wiki changed: confirmation rule not found")
    return WIKI.replace(_CONFIRMATION_RULE, _CONFIRMATION_REPLACEMENT) + "\n\n" + _PROTOCOL


# ------------------------------------------------------------ output -> decision
def generation_to_decision(gen: Generation) -> tuple[Decision | None, str | None]:
    """Map one model sample to a Decision. Returns (decision, problem).

    decision is None when the sample cannot be used (problem says why). A sample with
    plain text and no tool call is returned as Respond with problem="unstructured".
    """
    if gen.tool_calls:
        call = gen.tool_calls[0]
        problem = "multiple_tool_calls" if len(gen.tool_calls) > 1 else None
        if call.name == USER_MESSAGE_TOOL_NAME:
            text = str(call.arguments.get("content", "")).strip()
            mtype = call.arguments.get("message_type")
            if mtype == "clarifying_question":
                return Question(text), problem
            if mtype == "confirmation":
                return Question(text, purpose="confirmation"), problem
            if mtype == "response":
                return Respond(text), problem
            return Respond(text), f"bad_message_type:{mtype!r}"
        if call.name in WRITE_TOOLS or call.name in TERMINAL_TOOLS:
            return Action(call.name, call.arguments), problem
        if call.name in READ_ONLY_TOOLS:
            return Lookup(call.name, call.arguments), problem
        return None, f"unknown_tool:{call.name}"
    if gen.parse_error:
        return None, f"parse_error:{gen.parse_error}"
    if gen.content:
        return Respond(gen.content), "unstructured"
    return None, "empty"


# --------------------------------------------------------------- decision logging
@dataclass
class DecisionLog:
    policy: str
    candidates: list[dict[str, Any]]
    disagreement: float | None
    threshold: float | None
    decision: dict[str, Any]
    notes: list[str] = field(default_factory=list)


class Policy:
    """Base class: shared prompting, sampling and decision logging."""

    name = "base"
    system_prompt_version = SYSTEM_PROMPT_VERSION

    def __init__(self, seed: int = 0):
        self.seed = seed
        self.logs: list[DecisionLog] = []

    def system_prompt(self) -> str:
        return base_system_prompt()

    def build_messages(self, messages: list[dict]) -> list[dict]:
        return [{"role": "system", "content": self.system_prompt()}, *messages]

    def sample(self, messages: list[dict], tools: list[dict], model: ModelClient,
               temperature: float = 0.0, n: int = 1) -> list[Generation]:
        return model.generate(self.build_messages(messages), agent_tools(tools),
                              temperature=temperature, n=n, seed=self.seed + len(messages))

    def record(self, entry: DecisionLog) -> None:
        self.logs.append(entry)
        log.info("decide %s", json.dumps(asdict(entry))[:500])

    def decide(self, messages: list[dict], tools: list[dict], model: ModelClient) -> Decision:
        raise NotImplementedError


def _fallback_respond(problem: str | None) -> Respond:
    return Respond(f"[agent produced no usable decision: {problem}]")


class PlaceholderPolicy(Policy):
    """Phase 1 smoke-test policy: one greedy sample, executed as-is."""

    name = "placeholder"

    def decide(self, messages, tools, model):
        gen = self.sample(messages, tools, model)[0]
        decision, problem = generation_to_decision(gen)
        decision = decision or _fallback_respond(problem)
        self.record(DecisionLog(self.name, [gen.to_dict()], None, None,
                                decision_to_dict(decision), [problem] if problem else []))
        return decision


# ================================================================ study policies
# High-risk tools: they change orders or refunds and cannot be undone through the
# agent's tools. A property of the tool, so the policy may use it; it matches the
# project's risk rule (metrics.IRREVERSIBLE), which a test checks.
HIGH_RISK_TOOLS: frozenset[str] = frozenset({
    "cancel_pending_order", "return_delivered_order_items", "exchange_delivered_order_items",
})

FALLBACK_QUESTION = ("Before I make any changes: which order do you mean, and what exactly "
                     "would you like changed?")


# The simulated user's fixed answer to a confirmation request (simulator.py).
CONFIRMATION_REPLY = "Yes, I confirm."


def asked_before(messages: list[dict]) -> bool:
    """True if the agent already asked the user a clarifying question in this episode.

    In evaluate.py's transcript, an assistant message with text and no tool calls is
    always a question (a Respond ends the episode). A confirmation request is the one
    the user answered with CONFIRMATION_REPLY; it does not count."""
    for m, nxt in zip(messages, messages[1:]):
        if (m.get("role") == "assistant" and m.get("content") and not m.get("tool_calls")
                and nxt.get("content") != CONFIRMATION_REPLY):
            return True
    return False


def is_clarification(d: Decision | None) -> bool:
    return isinstance(d, Question) and d.purpose == "clarification"


def is_write(d: Decision | None) -> bool:
    return isinstance(d, Action) and d.tool_name in WRITE_TOOLS


def _norm(v: Any) -> Any:
    if isinstance(v, str):
        return " ".join(v.split()).casefold()
    if isinstance(v, list):
        return [_norm(x) for x in v]
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in v.items()}
    return v


def key_args(args: dict[str, Any]) -> dict[str, Any]:
    """The arguments that decide what a call does, in a canonical form: case and
    spacing in strings, list order and empty optional fields are ignored. Paired
    lists (item_ids[i] -> new_item_ids[i]) are compared as a set of pairs."""
    a = {k: _norm(v) for k, v in args.items() if v not in (None, "", [])}
    items, new = a.pop("item_ids", None), a.pop("new_item_ids", None)
    if isinstance(items, list) and isinstance(new, list) and len(items) == len(new):
        a["item_pairs"] = sorted([str(i), str(n)] for i, n in zip(items, new))
    else:
        if items is not None:
            a["item_ids"] = sorted(map(str, items)) if isinstance(items, list) else items
        if new is not None:
            a["new_item_ids"] = sorted(map(str, new)) if isinstance(new, list) else new
    return a


def signature(d: Decision) -> tuple:
    """What two candidates must share to count as the same decision: the tool and its
    key arguments (key_args). Message wording is ignored: two questions agree, as do
    two final responses."""
    if isinstance(d, (Action, Lookup)):
        return (d.kind, d.tool_name, json.dumps(key_args(d.args), sort_keys=True, default=str))
    if isinstance(d, Question):
        return (d.kind, d.purpose)
    return (d.kind,)


def vote(decisions: list[Decision]) -> tuple[Decision, float]:
    """Majority decision (ties go to the earliest sample) and disagreement in [0, 1):
    the share of candidates that differ from it."""
    counts: dict[tuple, int] = {}
    for d in decisions:
        counts[signature(d)] = counts.get(signature(d), 0) + 1
    top = max(counts.values())
    winner = next(d for d in decisions if counts[signature(d)] == top)
    return winner, 1.0 - top / len(decisions)


def wrote_before(messages: list[dict]) -> bool:
    """True if the agent already called a write tool in this episode."""
    return any(call.get("function", {}).get("name") in WRITE_TOOLS
               for m in messages if m.get("role") == "assistant"
               for call in m.get("tool_calls") or [])


PREMATURE_RESPONSE_NOTE = (
    "[Note from the system, not the user: you sent a `response`, which ends the conversation, "
    "before changing anything for the user. If your message asks the user something or needs "
    "their reply, send it again with message_type `clarifying_question` or `confirmation`. "
    "If you are finished, send the same `response` again.]")


class SingleSamplePolicy(Policy):
    """One greedy sample, with an optional addendum to the system prompt."""

    addendum = ""

    def system_prompt(self) -> str:
        base = base_system_prompt()
        return base + "\n\n" + self.addendum if self.addendum else base

    def check_premature_response(self, decision, messages, tools, model, cands, notes):
        """A final `response` sent before any write often asks the user something (models
        trained on tau-bench ask for confirmation). Show the model its draft once and let
        it relabel the message; every relabel is logged in `notes`."""
        if (not isinstance(decision, Respond) or wrote_before(messages)
                or decision.text.startswith("[agent produced no usable decision")):
            return decision
        retry = [*messages, {"role": "assistant", "content": decision.text},
                 {"role": "user", "content": PREMATURE_RESPONSE_NOTE}]
        gen = self.sample(retry, tools, model)[0]
        cands.append(gen.to_dict())
        new, problem = generation_to_decision(gen)
        if new is None:
            notes.append(f"premature_response_check_failed:{problem}")
            return decision
        label = new.purpose if isinstance(new, Question) else new.kind
        notes.append(f"premature_response_check:{label}")
        return new

    def greedy(self, messages, tools, model) -> tuple[Decision, list[dict], list[str]]:
        """One greedy sample -> (decision, candidate dicts, notes)."""
        gen = self.sample(messages, tools, model)[0]
        decision, problem = generation_to_decision(gen)
        decision = decision or _fallback_respond(problem)
        cands, notes = [gen.to_dict()], [problem] if problem else []
        decision = self.check_premature_response(decision, messages, tools, model, cands, notes)
        return decision, cands, notes

    def decide(self, messages, tools, model):
        decision, cands, notes = self.greedy(messages, tools, model)
        self.record(DecisionLog(self.name, cands, None, None, decision_to_dict(decision), notes))
        return decision


class PromptedPolicy(SingleSamplePolicy):
    """Baseline: the model decides when to ask, with neutral guidance."""

    name = "prompted"
    system_prompt_version = "prompted-v1"
    addendum = ("# When to ask\n"
                "- If you can find missing information with the tools, look it up instead of "
                "asking.\n"
                "- If the request is ambiguous and the tools cannot settle it, ask the user one "
                "clarifying question before you change anything.")


class AlwaysActPolicy(SingleSamplePolicy):
    """Never asks. A question is re-sampled once with a reminder; if the model still
    asks, the policy gives up with a Respond (no write, no user turn)."""

    name = "always_act"
    system_prompt_version = "always-act-v1"
    addendum = ("# When to ask\n"
                "- Never ask the user clarifying questions. Find missing information with the tools, "
                "and when it stays unclear, act on your best judgment.")
    reminder = ("Reminder: you may not ask the user clarifying questions. Call a tool, or "
                "send a `response` if you cannot proceed.")

    def decide(self, messages, tools, model):
        decision, cands, notes = self.greedy(messages, tools, model)
        if is_clarification(decision):
            retry = [*messages, {"role": "user", "content": self.reminder}]
            decision, more_cands, more_notes = self.greedy(retry, tools, model)
            cands += more_cands
            notes += ["question_resampled", *more_notes]
            if is_clarification(decision):
                decision = Respond(decision.text)
                notes.append("question_suppressed")
        self.record(DecisionLog(self.name, cands, None, None, decision_to_dict(decision), notes))
        return decision


class AlwaysAskPolicy(PromptedPolicy):
    """Prompted policy, but the first write action of an episode is replaced by a
    fixed clarifying question unless the agent has already asked something."""

    name = "always_ask"

    def decide(self, messages, tools, model):
        decision, cands, notes = self.greedy(messages, tools, model)
        if is_write(decision) and not asked_before(messages):
            notes.append(f"write_replaced_by_question:{decision.tool_name}")
            decision = Question(FALLBACK_QUESTION)
        self.record(DecisionLog(self.name, cands, None, None, decision_to_dict(decision), notes))
        return decision


class SelfConsistencyPolicy(PromptedPolicy):
    """Samples n candidates at `temperature` and takes the majority. If the majority
    is a write action, the candidates disagree by more than the threshold, and the
    agent has not asked yet, it asks instead (in a candidate's own words if one of
    them was a question). Unusable samples are dropped before voting."""

    name = "self_consistency"

    def __init__(self, threshold: float = 0.4, n: int = 5, temperature: float = 1.0, seed: int = 0):
        super().__init__(seed)
        self.threshold, self.n, self.temperature = threshold, n, temperature

    def threshold_for(self, decision: Decision) -> float:
        return self.threshold

    def decide(self, messages, tools, model):
        gens = self.sample(messages, tools, model, temperature=self.temperature, n=self.n)
        cands = [g.to_dict() for g in gens]
        decisions, notes = [], []
        for g in gens:
            d, problem = generation_to_decision(g)
            if problem:
                notes.append(problem)
            if d is not None:
                decisions.append(d)
        if not decisions:
            decision, disagreement, threshold = _fallback_respond("no usable sample"), None, None
        else:
            decision, disagreement = vote(decisions)
            decision = self.check_premature_response(decision, messages, tools, model, cands, notes)
            threshold = self.threshold_for(decision)
            if is_write(decision) and disagreement > threshold and not asked_before(messages):
                notes.append(f"write_gated:{decision.tool_name}")
                question = next((d for d in decisions if is_clarification(d)), None)
                decision = Question(question.text if question else FALLBACK_QUESTION)
        self.record(DecisionLog(self.name, cands, disagreement, threshold,
                                decision_to_dict(decision), notes))
        return decision


class RiskAwarePolicy(SelfConsistencyPolicy):
    """Self-consistency with threshold_high for HIGH_RISK_TOOLS and threshold for the
    other write tools (threshold_high <= threshold: stricter for high risk)."""

    name = "risk_aware"

    def __init__(self, threshold: float = 0.4, threshold_high: float = 0.2, **kw: Any):
        super().__init__(threshold, **kw)
        self.threshold_high = threshold_high

    def threshold_for(self, decision: Decision) -> float:
        if isinstance(decision, Action) and decision.tool_name in HIGH_RISK_TOOLS:
            return self.threshold_high
        return self.threshold


POLICIES: dict[str, type[Policy]] = {
    p.name: p for p in (AlwaysActPolicy, AlwaysAskPolicy, PromptedPolicy,
                        SelfConsistencyPolicy, RiskAwarePolicy)
}


def make_policy(name: str, thresholds: dict[str, float] | None = None, **kw: Any) -> Policy:
    """Build a policy by name. `thresholds` holds calibrated values
    ({"threshold": ..., "threshold_high": ...}); only the sampling policies use them."""
    cls = POLICIES[name]
    t = thresholds or {}
    if cls is RiskAwarePolicy:
        kw.update({k: t[k] for k in ("threshold", "threshold_high") if k in t})
    elif cls is SelfConsistencyPolicy and "threshold" in t:
        kw["threshold"] = t["threshold"]
    return cls(**kw)
