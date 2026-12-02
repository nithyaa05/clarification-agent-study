# Clarification decisions in τ-bench retail

Nithyaa's dataset and evaluation component for the project proposal. The project uses the original [τ-bench](https://github.com/sierra-research/tau-bench) retail environment and its database-state reward, with controlled user-query variants. The source checkout used to generate the files is commit `59a200c6d575d595120f1cb70fea53cef0632f6b`.

## Contents

- `data/test.json`: 90 evaluation cases, 30 of each ambiguity class.
- `data/calibration.json`: 15 separate cases, five of each class. Source users are disjoint from the test set.
- `dataset.py`: deterministic generation and label validation.
- `simulator.py`: deterministic responses for user clarification and confirmation.
- `evaluate.py`: episode runner using τ-bench's tools, database, and success criterion.
- `metrics.py`: task success, unnecessary questions, wrong actions, irreversible errors, user turns, and clarification rates; aggregation by any grouping key.
- `report/nithyaa_sections.md`: literature review and draft report sections.

## Setup and checks

Use Python 3.11 or newer. Clone the pinned source and install it in a virtual environment:

```sh
git clone https://github.com/sierra-research/tau-bench.git ../tau-bench
git -C ../tau-bench checkout 59a200c6d575d595120f1cb70fea53cef0632f6b
python3.11 -m venv .venv
.venv/bin/pip install -e ../tau-bench
.venv/bin/python dataset.py generate --tau-root ../tau-bench
.venv/bin/python -m unittest discover -s tests -v
```

`dataset.py validate` checks the committed JSON counts and labels without the upstream checkout. `generate` additionally verifies each expected action against the pinned tasks and each lookup suffix against the user's orders.

## Policy integration

Call `run_dataset(instances, policy, model)` from `evaluate.py`. A policy exposes `decide(messages, tools, model)`. It returns one of:

```python
{"type": "lookup", "tool": "get_user_details", "arguments": {"user_id": "..."}}
{"type": "action", "tool": "cancel_pending_order", "arguments": {"order_id": "...", "reason": "..."}}
{"type": "ask", "content": "Which order do you mean?"}
{"type": "ask", "purpose": "confirmation", "content": "Do you confirm?"}
{"type": "done"}
```

The agent receives only `user_query`, messages, tool responses, and tool definitions. Keep `expected_action`, `expected_behavior`, `clarification_answer`, and `label_evidence` in the evaluator; never place full JSON instances in the policy prompt. A `confirmation` request is a user turn but is not counted as a clarification. The simulator answers it affirmatively.

The generated queries specify item IDs and saved payment-method IDs where the source write action requires them. This makes the source goal unambiguous and machine-checkable but less natural than the original conversation. Each case is an adapted research stimulus, not a verbatim τ-bench task. The `requires_clarification` prompt deliberately withholds both target order and operation; its first answer supplies the complete intended request. This is a controlled but easy ambiguity type. Human review and more natural paraphrases are recommended before drawing broad conclusions.

No model experiments have been run in this repository; numerical result sections remain pending Sharada's policies and models.
