# When should a retail agent ask a question?

This project uses the [τ-bench retail tasks](https://github.com/sierra-research/tau-bench) to test when an agent should act, look up missing information, or ask the user.

## Files

- `data/test.json`: 90 examples (30 in each category).
- `data/calibration.json`: 15 separate examples (5 in each category). The calibration and test sets use different customers.
- `dataset.py`: builds the examples and checks the labels.
- `simulator.py`: gives a fixed answer when the agent asks the user.
- `evaluate.py`: runs an agent with the τ-bench tools and checks task success.
- `metrics.py`: calculates the six metrics in the proposal.
- `models.py`, `configs/models.yaml`: the model clients, with a disk cache and usage log. `api` is Claude Haiku 5.5, `open` is Qwen2.5-7B-Instruct, and `opus` (Claude Opus 5.5, about 40x the cost of `api`) is an optional comparison.
- `policies.py`: the five clarification policies.
- `experiments.py`: calibrates the sampling policies and runs every policy on the test set.
- `results/`: the results from our runs (see "Results" below).
- `scripts/plot_tradeoff.py`: draws the tradeoff plots.
- `tests/`: unit tests.
- `requirements.txt`, `requirements-vllm.txt`: Python packages (the second is only for the GPU machine that serves Qwen).
- `NEXT_STEPS.md`: how we ran Qwen on Kaggle (two T4 GPUs, vLLM 0.11).

## Setup

Use Python 3.11 or newer. The dataset was made with τ-bench commit `59a200c6d575d595120f1cb70fea53cef0632f6b`.

```sh
git clone https://github.com/sierra-research/tau-bench.git ../tau-bench
git -C ../tau-bench checkout 59a200c6d575d595120f1cb70fea53cef0632f6b
python3.11 -m venv .venv
.venv/bin/pip install -e ../tau-bench
.venv/bin/pip install -r requirements.txt
.venv/bin/python dataset.py validate
.venv/bin/python -m unittest discover -s tests
```

To rebuild the JSON files, run `.venv/bin/python dataset.py generate --tau-root ../tau-bench`.

## Using a policy

`evaluate.run_dataset(instances, policy, model)` expects the policy to have `decide(messages, tools, model)`. Each decision is a dictionary, for example:

```python
{"type": "lookup", "tool": "get_user_details", "arguments": {"user_id": "..."}}
{"type": "action", "tool": "cancel_pending_order", "arguments": {"order_id": "...", "reason": "..."}}
{"type": "ask", "content": "Which order do you mean?"}
{"type": "ask", "purpose": "confirmation", "content": "Do you confirm?"}
{"type": "respond", "content": "Your order has been cancelled."}
{"type": "done"}
```

Only give the policy the messages and tool information. The expected action, labels, and clarification answer are for grading and should stay hidden. A confirmation counts as a user turn, but it is not a clarification question.

The examples are controlled versions of the original tasks. Some include item and payment IDs so the expected action is clear. The ambiguous examples leave out both the order choice and the requested change, so they test a fairly obvious kind of ambiguity.

## Policies

| Policy | What it does |
|---|---|
| `always_act` | Acts or looks things up, and never asks. If the model asks anyway, it samples again once with a reminder, then gives up. |
| `always_ask` | Like `prompted`, but asks a fixed clarifying question before its first write action. |
| `prompted` | One greedy sample. The model decides when to ask. |
| `self_consistency` | Samples 5 candidates and takes the majority. If the majority is a write action and the samples disagree on its key arguments (tool, order, items, payment, address) by more than a threshold, it asks instead (only once per episode). Case, spacing and list order don't count as disagreement. |
| `risk_aware` | Like `self_consistency`, with a stricter threshold for cancellations, returns and exchanges. The risk is read from the tool name, never from the labels. |

The two thresholds are tuned on `data/calibration.json` only. In our runs, calibration picked 0.8 for both models and both policies. With 5 samples, disagreement can never be more than 0.8, so the gate never fired, and `self_consistency` and `risk_aware` gave identical results. The `self_consistency` policy asks for temperature 1.0, but Claude models ignore temperature and seed settings.

The agent talks to the user through one tool with three message types: `clarifying_question`, `confirmation` (approve an action; the simulated user always says yes, and it is not counted as a clarification) and `response` (the final reply, which ends the episode). Models trained on τ-bench often send a question as a final `response`. When that happens before the agent has changed anything, the agent is shown its draft once and asked to relabel it; each relabel is logged as `premature_response_check:<label>` in the decision log, so the report can count them. `transfer_to_human_agents` is executed as a normal action, so a transfer counts as a failed task.

## Running experiments

```sh
.venv/bin/python experiments.py calibrate --model open    # writes results/open/calibration.json
.venv/bin/python experiments.py run --model open          # all five policies on the test set
.venv/bin/python experiments.py run --model api --limit 6 --policies prompted   # a small trial
.venv/bin/python experiments.py rescore --model api        # recompute metrics from saved transcripts, no model calls
```

Then `.venv/bin/python scripts/plot_tradeoff.py` draws question rate against wrong-action rate for every policy and model, as `results/tradeoff_<metric>.png` with a CSV of the same numbers. `--metric` can be `wrong_action_rate` (default), `irreversible_error_rate` or `task_success_rate`.

Results go in `results/<model>/`: one episode file per policy, `summary.json` and `summary.md` (overall, by ambiguity type and by risk level) and `failures.json` for error analysis. Model outputs are cached in `.cache/llm`, so an interrupted run resumes cheaply. The `api` model needs `ANTHROPIC_API_KEY`. The `open` model uses a vLLM server if one is running, otherwise Hugging Face Transformers.

## Results

Our results are in `results/api/` (Claude Haiku 5.5) and `results/open/` (Qwen2.5-7B-Instruct). Start with each folder's `summary.md`.

| Model | Best policy | Task success | Question rate |
|---|---|---|---|
| Haiku 5.5 | `prompted` | 97% | 38% |
| Qwen2.5-7B | `prompted` | 62% | 44% |

For comparison, always asking gets 97% (Haiku) and 56% (Qwen) with far more questions, and never asking gets 66% and 31%. `results/opus-trial/` is a small trial run with Claude Opus 5.5 and is not part of the main results.
