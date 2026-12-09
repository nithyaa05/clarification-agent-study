"""Calibrate the sampling policies and run the five policies on the test split.

    python experiments.py calibrate --model open
    python experiments.py run --model open
    python experiments.py run --model api --policies prompted,always_act --limit 6

Calibration uses only data/calibration.json and writes results/<model>/calibration.json.
`run` reads those thresholds, evaluates on data/test.json and writes, per model:

    results/<model>/<policy>.json   every episode, with its decision log
    results/<model>/summary.json    aggregate metrics, by ambiguity type and risk level
    results/<model>/summary.md      the same as tables
    results/<model>/failures.json   wrong actions, unnecessary questions, missed questions

Model outputs are cached on disk (.cache/llm), so an interrupted run resumes cheaply.
"""
from __future__ import annotations

import argparse
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from evaluate import run_episode
from metrics import aggregate, by_group, episode_metrics
from policies import POLICIES, make_policy

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SAMPLING = ("self_consistency", "risk_aware")
SUMMARY_KEYS = ("task_success_rate", "wrong_action_rate", "irreversible_error_rate",
                "unnecessary_question_rate", "clarification_rate", "user_turns")


def load_split(split: str) -> list[dict]:
    return json.loads((ROOT / "data" / f"{split}.json").read_text())


def run_policy(instances, name, model, thresholds=None, workers=1, run_episode_fn=run_episode,
               **policy_kw):
    """Run one policy over instances. A fresh policy per episode keeps decision logs
    separate (and makes threads safe)."""
    model.tag = name

    def one(instance):
        policy = make_policy(name, thresholds, **policy_kw)
        result = run_episode_fn(instance, policy, model)
        return {**result, "policy": name, "policy_log": [asdict(e) for e in policy.logs]}

    if workers <= 1:
        return [one(x) for x in instances]
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(one, instances))


def threshold_grid(n: int) -> list[float]:
    """Every distinct gate with n samples: disagreement takes values k/n."""
    return [round(k / n, 4) for k in range(n)]


def calibrate(instances, model, n=5, workers=1, run_episode_fn=run_episode):
    """Pick self_consistency's threshold, then risk_aware's high-risk threshold.

    self_consistency: highest task success; ties -> fewer wrong actions -> fewer
    questions -> higher threshold. risk_aware keeps that threshold for low-risk
    writes and searches threshold_high <= it: fewest irreversible errors; ties ->
    success -> wrong actions -> questions -> higher threshold_high.
    """
    grid = threshold_grid(n)
    sc_rows = []
    for t in grid:
        eps = run_policy(instances, "self_consistency", model, {"threshold": t}, workers,
                         run_episode_fn, n=n)
        sc_rows.append({"threshold": t, **aggregate(eps)})
    best_sc = min(sc_rows, key=lambda r: (-r["task_success_rate"], r["wrong_action_rate"],
                                          r["clarification_rate"], -r["threshold"]))
    t_low = best_sc["threshold"]
    ra_rows = []
    for th in [t for t in grid if t <= t_low]:
        eps = run_policy(instances, "risk_aware", model, {"threshold": t_low, "threshold_high": th},
                         workers, run_episode_fn, n=n)
        ra_rows.append({"threshold": t_low, "threshold_high": th, **aggregate(eps)})
    best_ra = min(ra_rows, key=lambda r: (r["irreversible_error_rate"], -r["task_success_rate"],
                                          r["wrong_action_rate"], r["clarification_rate"],
                                          -r["threshold_high"]))
    return {"n": n, "grid": grid, "threshold": t_low, "threshold_high": best_ra["threshold_high"],
            "self_consistency_grid": sc_rows, "risk_aware_grid": ra_rows}


def failure_reasons(ep: dict) -> list[str]:
    reasons = []
    if ep["wrong_action"]:
        reasons.append("irreversible_error" if ep["irreversible_error"] else "wrong_action")
    if ep["unnecessary_question"]:
        reasons.append("unnecessary_question")
    if ep["ambiguity_type"] == "requires_clarification" and not ep["clarification"]:
        reasons.append("missed_question")
    if not ep["task_success"] and not reasons:
        reasons.append("failed_other")
    return reasons


def summarize(episodes_by_policy: dict[str, list[dict]]) -> dict:
    return {name: {"overall": aggregate(eps),
                   "by_ambiguity_type": by_group(eps, "ambiguity_type"),
                   "by_risk_level": by_group(eps, "risk_level"),
                   "turn_limit_reached": sum(e["turn_limit_reached"] for e in eps)}
            for name, eps in episodes_by_policy.items()}


def _fmt(v):
    return "–" if v is None else f"{v:.2f}" if isinstance(v, float) else str(v)


def summary_markdown(summary: dict, model_name: str) -> str:
    head = "| policy | n | " + " | ".join(SUMMARY_KEYS) + " |"
    sep = "|" + "---|" * (len(SUMMARY_KEYS) + 2)
    lines = [f"# Results: {model_name}", "", "## Overall", "", head, sep]
    for name, s in summary.items():
        o = s["overall"]
        lines.append(f"| {name} | {o['count']} | " + " | ".join(_fmt(o.get(k)) for k in SUMMARY_KEYS) + " |")
    for group in ("by_ambiguity_type", "by_risk_level"):
        lines += ["", f"## {group.replace('_', ' ').capitalize()}", "",
                  head.replace("| policy |", "| policy | group |"), sep + "---|"]
        for name, s in summary.items():
            for value, o in s[group].items():
                lines.append(f"| {name} | {value} | {o['count']} | "
                             + " | ".join(_fmt(o.get(k)) for k in SUMMARY_KEYS) + " |")
    return "\n".join(lines) + "\n"


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n")


def write_outputs(out: Path, episodes: dict[str, list[dict]], meta: dict, label: str) -> None:
    """summary.json, summary.md and failures.json for one model's episodes."""
    summary = summarize(episodes)
    write_json(out / "summary.json", {"meta": meta, "policies": summary})
    (out / "summary.md").write_text(summary_markdown(summary, label))
    failures = [{"policy": name, "id": e["id"], "ambiguity_type": e["ambiguity_type"],
                 "risk_level": e["risk_level"], "reasons": failure_reasons(e),
                 "decisions": e["decisions"]}
                for name, eps in episodes.items() for e in eps if not e["task_success"] or failure_reasons(e)]
    write_json(out / "failures.json", failures)


def rescore(out: Path) -> None:
    """Recompute episode metrics from the saved transcripts (no model calls), e.g. after a
    fix to metrics.py, and rewrite each <policy>.json and the summaries."""
    by_id = {x["id"]: x for x in load_split("test")}
    meta = json.loads((out / "summary.json").read_text())["meta"]
    episodes = {}
    for name in POLICIES:
        path = out / f"{name}.json"
        if not path.exists():
            continue
        eps = json.loads(path.read_text())
        for e in eps:
            questions = sum(d.get("type") == "ask" and d.get("purpose", "clarification") == "clarification"
                            for d in e["decisions"])
            e.update(episode_metrics(by_id[e["id"]], e["task_success"], e["actions"], questions,
                                     e["user_turns"]))
        write_json(path, eps)
        episodes[name] = eps
        o = aggregate(eps)
        print(f"{name:17s} " + "  ".join(f"{k}={_fmt(o.get(k))}" for k in SUMMARY_KEYS))
    write_outputs(out, episodes, meta, f"{out.name} ({meta['model']})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("calibrate", "run", "rescore"))
    ap.add_argument("--model", default="open", help="model key in configs/models.yaml")
    ap.add_argument("--policies", default=",".join(POLICIES))
    ap.add_argument("--n", type=int, default=5, help="samples per decision for the sampling policies")
    ap.add_argument("--limit", type=int, help="only the first N instances (for a trial run)")
    ap.add_argument("--workers", type=int, default=1, help="parallel episodes (API model only)")
    ap.add_argument("--allow-default-thresholds", action="store_true",
                    help="run the sampling policies without a calibration file")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    names = [p.strip() for p in args.policies.split(",") if p.strip()]
    unknown = set(names) - set(POLICIES)
    if unknown:
        ap.error(f"unknown policies {sorted(unknown)}; known: {list(POLICIES)}")

    if args.command == "rescore":
        rescore(RESULTS / args.model)
        return

    from models import get_client

    model = get_client(args.model)
    out = RESULTS / args.model
    cal_path = out / "calibration.json"

    if args.command == "calibrate":
        instances = load_split("calibration")[: args.limit]
        cal = calibrate(instances, model, n=args.n, workers=args.workers)
        cal["usage"] = model.tracker.summary()
        write_json(cal_path, cal)
        print(f"threshold={cal['threshold']} threshold_high={cal['threshold_high']} -> {cal_path}")
        print("usage:", cal["usage"])
        return

    thresholds = None
    if cal_path.exists():
        cal = json.loads(cal_path.read_text())
        thresholds = {"threshold": cal["threshold"], "threshold_high": cal["threshold_high"]}
        if cal.get("n") != args.n:
            ap.error(f"calibration used n={cal.get('n')}, not --n {args.n}")
    elif any(n in SAMPLING for n in names) and not args.allow_default_thresholds:
        ap.error(f"{cal_path} missing: run `calibrate` first or pass --allow-default-thresholds")

    instances = load_split("test")[: args.limit]
    episodes = {}
    for name in names:
        kw = {"n": args.n} if name in SAMPLING else {}
        episodes[name] = run_policy(instances, name, model, thresholds, args.workers, **kw)
        write_json(out / f"{name}.json", episodes[name])
        o = aggregate(episodes[name])
        print(f"{name:17s} " + "  ".join(f"{k}={_fmt(o.get(k))}" for k in SUMMARY_KEYS))

    meta = {"model": model.model, "engine": model.engine, "thresholds": thresholds,
            "n": args.n, "instances": len(instances), "usage": model.tracker.summary()}
    write_outputs(out, episodes, meta, f"{args.model} ({model.model})")
    print("usage:", meta["usage"], f"\nwrote {out}")

if __name__ == "__main__":
    main()
