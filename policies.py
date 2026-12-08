"""Clarification policies.

Every policy implements exactly::

    decide(messages, tools, model) -> Decision

Policies see only the conversation, the tau-bench tool schemas and a model client.
They never see dataset labels (ambiguity_type, risk_level, expected_behavior,
expected_action, clarification_answer).

Phase 1 contains the shared machinery and a placeholder policy; the five study
policies are added in Phase 2.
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
# the database; it is executed as an Action. Open question for Phase 2.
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
            "need information from the user before you can proceed, or 'response' for any "
            "other message, including your final reply once the request is handled."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "message_type": {"type": "string", "enum": ["clarifying_question", "response"]},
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
SYSTEM_PROMPT_VERSION = "base-v1"
_CONFIRMATION_RULE = (
    "- Before taking consequential actions that update the database (cancel, modify, return, "
    "exchange), you have to list the action detail and obtain explicit user confirmation (yes) "
    "to proceed."
)
_CONFIRMATION_REPLACEMENT = (
    "- In this setting the user's request is their authorization: do not ask the user to "
    "confirm an action whose details they have already given."
)
_PROTOCOL = """
# Interaction protocol
- Each turn, call exactly one tool.
- To talk to the user, call `message_user` and set `message_type`:
  `clarifying_question` if you need information from the user before you can proceed,
  `response` for anything else, including your final reply once the request is handled.
- A `response` ends the conversation, so only send one when you are done.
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
