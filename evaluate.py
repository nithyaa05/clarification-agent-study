"""Run a Sharada policy against a tau-bench retail task and Nithyaa's user variants.

The policy must expose decide(messages, tools, model) and return a dict:
{"type": "ask", "content": "..."}, {"type": "lookup" or "action", "tool": "...", "arguments": {...}},
or {"type": "done"}. The environment's original task remains the success oracle.
"""
from __future__ import annotations

import json
from pathlib import Path

from metrics import episode_metrics
from simulator import SimulatedUser


def _tau_env(instance):
    try:
        from tau_bench.envs.retail.env import MockRetailDomainEnv
    except ImportError as exc:
        raise RuntimeError("Install the pinned tau-bench checkout first; see README.md") from exc
    env = MockRetailDomainEnv(user_strategy="human", task_index=instance["source_task_index"])
    env.user = SimulatedUser(instance)
    return env


def run_episode(instance, policy, model=None, max_turns=12, env_factory=_tau_env):
    from tau_bench.types import Action

    env = env_factory(instance)
    start = env.reset(task_index=instance["source_task_index"])
    messages = [{"role": "user", "content": start.observation}]
    actions = []
    questions = 0
    for _ in range(max_turns):
        decision = policy.decide(messages, env.tools_info, model)
        if decision["type"] == "done":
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
        messages.extend([
            {"role": "assistant", "content": json.dumps(decision)},
            {"role": "user" if decision["type"] == "ask" else "tool", "content": response.observation},
        ])
        if response.done:
            break
    success = env.calculate_reward().reward == 1.0
    result = episode_metrics(instance, success, actions, questions, env.user.responses)
    return {"id": instance["id"], "original_task_id": instance["original_task_id"],
            "ambiguity_type": instance["ambiguity_type"], "risk_level": instance["risk_level"],
            **result, "actions": actions, "turn_limit_reached": len(actions) >= max_turns}


def run_dataset(instances, policy, model=None, max_turns=12):
    return [run_episode(x, policy, model, max_turns) for x in instances]


def save_results(path, episodes):
    Path(path).write_text(json.dumps(list(episodes), indent=2) + "\n")
