"""Run a policy against a tau-bench retail task and the user-query variants.

The policy must expose decide(messages, tools, model) and return either a Decision
object from policies.py (Action, Lookup, Question, Respond) or a dict:
{"type": "ask", "content": "...", "purpose": "clarification"|"confirmation"},
{"type": "lookup" or "action", "tool": "...", "arguments": {...}},
{"type": "respond", "content": "..."} (final answer; ends the episode), or {"type": "done"}.
The environment's original task remains the success oracle.

The transcript passed to the policy is in OpenAI chat format: tool calls are assistant
messages with `tool_calls`, followed by a `tool` message with the matching
`tool_call_id`; questions are assistant text followed by the user's reply.
"""
from __future__ import annotations

import json
from pathlib import Path

from metrics import episode_metrics
from simulator import SimulatedUser

# Single source of truth for the episode turn limit (one turn = one policy decision).
MAX_TURNS = 12


def _tau_env(instance):
    try:
        from tau_bench.envs.retail.env import MockRetailDomainEnv
    except ImportError as exc:
        raise RuntimeError("Install the pinned tau-bench checkout first; see README.md") from exc
    env = MockRetailDomainEnv(user_strategy="human", task_index=instance["source_task_index"])
    env.user = SimulatedUser(instance)
    return env


def normalize_decision(decision):
    """Convert a policies.Decision object to the dict form; pass dicts through."""
    if isinstance(decision, dict):
        return decision
    kind = getattr(decision, "kind", None)
    if kind in {"action", "lookup"}:
        return {"type": kind, "tool": decision.tool_name, "arguments": dict(decision.args)}
    if kind == "question":
        return {"type": "ask", "content": decision.text, "purpose": decision.purpose}
    if kind == "respond":
        return {"type": "respond", "content": decision.text}
    raise ValueError(f"Unknown decision: {decision!r}")


def run_episode(instance, policy, model=None, max_turns=MAX_TURNS, env_factory=_tau_env):
    from tau_bench.types import Action

    env = env_factory(instance)
    start = env.reset(task_index=instance["source_task_index"])
    messages = [{"role": "user", "content": start.observation}]
    actions = []
    decisions = []
    questions = 0
    turns = 0
    for turns in range(1, max_turns + 1):
        decision = normalize_decision(policy.decide(messages, env.tools_info, model))
        decisions.append(decision)
        if decision["type"] == "done":
            break
        if decision["type"] == "respond":
            # Final answer: recorded but not sent to the simulated user, so it neither
            # reveals the clarification answer nor counts as a user turn.
            actions.append({"name": "respond", "kwargs": {"content": decision["content"]}})
            messages.append({"role": "assistant", "content": decision["content"]})
            break
        if decision["type"] == "ask":
            if decision.get("purpose", "clarification") == "clarification":
                questions += 1
            prompt = decision["content"]
            if decision.get("purpose") == "confirmation":
                prompt = "[confirmation] " + prompt
            action = Action(name="respond", kwargs={"content": prompt})
        elif decision["type"] in {"lookup", "action"}:
            action = Action(name=decision["tool"], kwargs=decision.get("arguments", {}))
        else:
            raise ValueError(f"Unknown decision type: {decision['type']}")
        response = env.step(action)
        actions.append({"name": action.name, "kwargs": action.kwargs})
        if decision["type"] == "ask":
            messages.extend([
                {"role": "assistant", "content": decision["content"]},
                {"role": "user", "content": response.observation},
            ])
        else:
            call_id = f"call_{turns}"
            messages.extend([
                {"role": "assistant", "content": None, "tool_calls": [{
                    "id": call_id, "type": "function",
                    "function": {"name": action.name, "arguments": json.dumps(action.kwargs)}}]},
                {"role": "tool", "tool_call_id": call_id, "name": action.name,
                 "content": response.observation},
            ])
        if response.done:
            break
    else:
        turns = max_turns + 1  # loop exhausted without a terminal decision
    success = env.calculate_reward().reward == 1.0
    result = episode_metrics(instance, success, actions, questions, env.user.responses)
    return {"id": instance["id"], "original_task_id": instance["original_task_id"],
            "ambiguity_type": instance["ambiguity_type"], "risk_level": instance["risk_level"],
            **result, "actions": actions, "decisions": decisions, "transcript": messages,
            "turn_limit_reached": turns > max_turns}


def run_dataset(instances, policy, model=None, max_turns=MAX_TURNS):
    return [run_episode(x, policy, model, max_turns) for x in instances]


def save_results(path, episodes):
    Path(path).write_text(json.dumps(list(episodes), indent=2) + "\n")
