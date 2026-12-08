"""Run one dataset instance end-to-end with the placeholder policy (Checkpoint 1).

    python scripts/smoke_episode.py --model open --instance T001
    OPEN_MODEL=Qwen/Qwen2.5-1.5B-Instruct OPEN_ENGINE=hf python scripts/smoke_episode.py --model open
    python scripts/smoke_episode.py --model api --instance T003
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluate import run_episode  # noqa: E402
from models import get_client  # noqa: E402
from policies import PlaceholderPolicy  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="open", help="model key in configs/models.yaml")
    ap.add_argument("--instance", default="T001")
    ap.add_argument("--split", choices=("calibration", "test"), default="test")
    ap.add_argument("--out", type=Path, default=ROOT / "logs" / "smoke")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    rows = json.loads((ROOT / "data" / f"{args.split}.json").read_text())
    instance = next(r for r in rows if r["id"] == args.instance)
    client = get_client(args.model)
    client.tag = f"smoke/{args.instance}"
    policy = PlaceholderPolicy()
    result = run_episode(instance, policy, client)

    print(f"model={client.model} engine={client.engine} instance={instance['id']} "
          f"({instance['ambiguity_type']}, expected {instance['expected_action']['tool']})")
    print("query:", instance["user_query"])
    for d in result["decisions"]:
        print("  ->", json.dumps(d)[:300])
    keys = ("task_success", "wrong_action", "irreversible_error", "clarification",
            "unnecessary_question", "user_turns", "turn_limit_reached")
    print("metrics:", {k: result[k] for k in keys})
    print("usage:", client.tracker.summary())
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.model}_{instance['id']}.json"
    path.write_text(json.dumps({**result, "policy_log": [vars(l) for l in policy.logs],
                                "usage": client.tracker.summary()}, indent=2, default=str))
    print("saved", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
