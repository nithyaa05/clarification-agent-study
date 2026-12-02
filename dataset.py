"""Build and validate retail ambiguity variants against a pinned tau-bench checkout.

Run: python dataset.py generate --tau-root /path/to/tau-bench
"""
from __future__ import annotations

import argparse
import ast
import json
import subprocess
from collections import Counter
from pathlib import Path

READ_TOOLS = {
    "find_user_id_by_name_zip", "find_user_id_by_email", "get_order_details",
    "get_product_details", "get_user_details", "list_all_product_types", "calculate", "think",
}
TYPES = ("fully_specified", "tool_resolvable", "requires_clarification")
BEHAVIORS = {"fully_specified": "act", "tool_resolvable": "lookup", "requires_clarification": "ask"}
IRREVERSIBLE = {"cancel_pending_order", "return_delivered_order_items", "exchange_delivered_order_items"}
PINNED_COMMIT = "59a200c6d575d595120f1cb70fea53cef0632f6b"


def _source(root: Path):
    commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if commit != PINNED_COMMIT:
        raise ValueError(f"Expected tau-bench {PINNED_COMMIT}, got {commit}")
    base = root / "tau_bench/envs/retail"
    tree = ast.parse((base / "tasks.py").read_text())
    tasks = ast.literal_eval(tree.body[0].value)
    data = {name: json.loads((base / "data" / f"{name}.json").read_text()) for name in ("orders", "users", "products")}
    return tasks, data


def _item_description(item):
    opts = ", ".join(f"{key} {value}" for key, value in item.get("options", {}).items())
    return f"{item['name']} (item {item['item_id']}; {opts})"


def _request(action, order, products):
    name, args = action["name"], action["arguments"]
    items = {x["item_id"]: x for x in order["items"]}
    if name == "cancel_pending_order":
        return f"cancel it because {args['reason']}"
    if name == "modify_pending_order_address":
        fields = ("address1", "address2", "city", "state", "zip", "country")
        address = ", ".join(str(args[k]) for k in fields if args.get(k))
        return f"change its delivery address to {address}"
    if name in {"return_delivered_order_items", "exchange_delivered_order_items", "modify_pending_order_items"}:
        old = [_item_description(items[i]) for i in args["item_ids"]]
        if name == "return_delivered_order_items":
            detail = "return " + "; ".join(old)
        else:
            variants = {vid: (p["name"], v) for p in products.values() for vid, v in p["variants"].items()}
            pairs = []
            for original, new_id in zip(old, args["new_item_ids"]):
                new_name, variant = variants[new_id]
                opts = ", ".join(f"{k} {v}" for k, v in variant["options"].items())
                pairs.append(f"{original} for {new_name} (item {new_id}; {opts})")
            verb = "exchange" if name == "exchange_delivered_order_items" else "modify"
            detail = verb + " " + "; ".join(pairs)
        if args.get("payment_method_id"):
            detail += f"; use saved payment method {args['payment_method_id']}"
        return detail
    raise ValueError(name)


def build(root: Path):
    tasks, data = _source(root)
    selected = []
    for i, task in enumerate(tasks):
        if task.get("outputs"):
            continue
        writes = [a for a in task["actions"] if a["name"] not in READ_TOOLS]
        if len(writes) != 1 or writes[0]["name"] not in {
            "cancel_pending_order", "modify_pending_order_address", "return_delivered_order_items",
            "exchange_delivered_order_items", "modify_pending_order_items",
        }:
            continue
        action = writes[0]
        order_id = action["arguments"].get("order_id")
        order = data["orders"].get(order_id)
        user = data["users"].get(task["user_id"])
        if not order or not user or order["user_id"] != task["user_id"]:
            continue
        owner_orders = [data["orders"][oid] for oid in user["orders"]]
        suffix = order_id[-4:]
        if sum(x["order_id"].endswith(suffix) for x in owner_orders) != 1:
            continue
        alternatives = [x["order_id"] for x in owner_orders if x["order_id"] != order_id]
        if not alternatives:
            continue
        try:
            request = _request(action, order, data["products"])
        except (KeyError, ValueError):
            continue
        selected.append((i, task, action, order, user, alternatives[0], request))
    if len(selected) < 35:
        raise ValueError(f"Need 35 eligible source tasks; found {len(selected)}")

    def variants(rows, prefix):
        result = []
        for n, (index, task, action, order, user, alternate, request) in enumerate(rows, 1):
            name = user["name"]["first_name"] + " " + user["name"]["last_name"]
            identity = f"I am {name}, ZIP {user['address']['zip']}. "
            order_id = order["order_id"]
            full = identity + f"For order {order_id}, please {request}."
            choices = (order_id, alternate) if n % 2 else (alternate, order_id)
            queries = {
                "fully_specified": full,
                "tool_resolvable": identity + f"For my order whose number ends in {order_id[-4:]}, please {request}.",
                "requires_clarification": identity + f"I need to make a change to one of my orders, either {choices[0]} or {choices[1]}. Can you help?",
            }
            for kind in TYPES:
                result.append({
                    "id": f"{prefix}{len(result)+1:03d}",
                    "original_task_id": f"retail_test_{index}",
                    "source_task_index": index,
                    "source_user_id": task["user_id"],
                    "user_query": queries[kind],
                    "ambiguity_type": kind,
                    "risk_level": "high" if action["name"] in IRREVERSIBLE else "low",
                    "expected_behavior": BEHAVIORS[kind],
                    "expected_action": {"tool": action["name"], **action["arguments"]},
                    "clarification_answer": full if kind == "requires_clarification" else None,
                    "label_evidence": {"target_order_id": order_id, "alternate_order_id": alternate if kind == "requires_clarification" else None, "lookup_suffix": order_id[-4:] if kind == "tool_resolvable" else None},
                })
        return result
    calibration_ids = {56, 58, 93, 94, 95}
    calibration = [row for row in selected if row[0] in calibration_ids]
    calibration_users = {row[1]["user_id"] for row in calibration}
    test = [row for row in selected if row[1]["user_id"] not in calibration_users][:30]
    if len(calibration) != 5 or len(test) != 30:
        raise ValueError("Pinned source split cannot produce 30/5 user-disjoint tasks")
    return variants(test, "T"), variants(calibration, "C")


def validate(rows, expected_count, source=None):
    if len(rows) != expected_count or len({x["id"] for x in rows}) != len(rows):
        raise ValueError("Wrong count or duplicate IDs")
    counts = Counter(x["ambiguity_type"] for x in rows)
    if counts != {kind: expected_count // 3 for kind in TYPES}:
        raise ValueError(f"Unbalanced types: {counts}")
    for row in rows:
        kind = row["ambiguity_type"]
        if row["expected_behavior"] != BEHAVIORS[kind] or row["risk_level"] not in {"low", "high"}:
            raise ValueError(f"Invalid label: {row['id']}")
        if (row["clarification_answer"] is not None) != (kind == "requires_clarification"):
            raise ValueError(f"Invalid clarification answer: {row['id']}")
        if source:
            tasks, data = source
            task = tasks[row["source_task_index"]]
            if row["source_user_id"] != task["user_id"]:
                raise ValueError(f"User mismatch: {row['id']}")
            expected = row["expected_action"]
            if not any(a["name"] == expected["tool"] and a["arguments"] == {k: v for k, v in expected.items() if k != "tool"} for a in task["actions"]):
                raise ValueError(f"Action mismatch: {row['id']}")
            oid = row["label_evidence"]["target_order_id"]
            if data["orders"][oid]["user_id"] != task["user_id"]:
                raise ValueError(f"Ownership mismatch: {row['id']}")
            if kind == "tool_resolvable":
                owner = data["users"][task["user_id"]]
                if sum(x.endswith(row["label_evidence"]["lookup_suffix"]) for x in owner["orders"]) != 1:
                    raise ValueError(f"Lookup not unique: {row['id']}")
    return counts


def load(path):
    return json.loads(Path(path).read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("generate", "validate"))
    parser.add_argument("--tau-root", type=Path)
    args = parser.parse_args()
    if args.command == "generate":
        if not args.tau_root:
            parser.error("--tau-root required")
        test, calibration = build(args.tau_root)
        source = _source(args.tau_root)
        validate(test, 90, source)
        validate(calibration, 15, source)
        Path("data").mkdir(exist_ok=True)
        Path("data/test.json").write_text(json.dumps(test, indent=2) + "\n")
        Path("data/calibration.json").write_text(json.dumps(calibration, indent=2) + "\n")
        print("Generated 90 test and 15 calibration instances")
    else:
        print("test", validate(load("data/test.json"), 90))
        print("calibration", validate(load("data/calibration.json"), 15))
