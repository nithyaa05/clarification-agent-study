"""Episode-level and aggregate evaluation metrics."""
from __future__ import annotations

from collections import defaultdict


def episode_metrics(instance, success, actions, questions, user_turns):
    expected = instance["expected_action"]
    writes = [a for a in actions if a.get("name") not in READ_ONLY and a.get("name") != "respond"]
    expected_args = {k: v for k, v in expected.items() if k != "tool"}
    incorrect = [a for a in writes if a["name"] != expected["tool"] or a.get("kwargs", {}) != expected_args]
    wrong = bool(incorrect)
    return {
        "task_success": bool(success),
        "unnecessary_question": instance["ambiguity_type"] != "requires_clarification" and questions > 0,
        "wrong_action": wrong,
        "irreversible_error": any(a["name"] in IRREVERSIBLE for a in incorrect),
        "user_turns": user_turns,
        "clarification": questions > 0,
    }


READ_ONLY = {
    "find_user_id_by_name_zip", "find_user_id_by_email", "get_order_details",
    "get_product_details", "get_user_details", "list_all_product_types", "calculate", "think",
}
IRREVERSIBLE = {"cancel_pending_order", "return_delivered_order_items", "exchange_delivered_order_items"}


def aggregate(episodes):
    rows = list(episodes)
    if not rows:
        return {"count": 0}
    keys = ("task_success", "wrong_action", "irreversible_error", "user_turns", "clarification")
    result = {"count": len(rows)}
    for key in keys:
        result[key if key == "user_turns" else key + "_rate"] = sum(row[key] for row in rows) / len(rows)
    eligible = [r for r in rows if r["ambiguity_type"] != "requires_clarification"]
    result["unnecessary_question_rate"] = sum(r["unnecessary_question"] for r in eligible) / len(eligible) if eligible else None
    return result


def by_group(episodes, key):
    groups = defaultdict(list)
    for row in episodes:
        groups[row[key]].append(row)
    return {value: aggregate(rows) for value, rows in sorted(groups.items())}
