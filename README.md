# When should a retail agent ask a question?

This is Nithyaa's part of the LLM project. It uses the [τ-bench retail tasks](https://github.com/sierra-research/tau-bench) to test when an agent should act, look up missing information, or ask the user.

## Files

- `data/test.json`: 90 examples (30 in each category).
- `data/calibration.json`: 15 separate examples (5 in each category). The calibration and test sets use different customers.
- `dataset.py`: builds the examples and checks the labels.
- `simulator.py`: gives a fixed answer when the agent asks the user.
- `evaluate.py`: runs an agent with the τ-bench tools and checks task success.
- `metrics.py`: calculates the six metrics in the proposal.
- `report/nithyaa_sections.md`: draft report writing.

## Setup

Use Python 3.11 or newer. The dataset was made with τ-bench commit `59a200c6d575d595120f1cb70fea53cef0632f6b`.

```sh
git clone https://github.com/sierra-research/tau-bench.git ../tau-bench
git -C ../tau-bench checkout 59a200c6d575d595120f1cb70fea53cef0632f6b
python3.11 -m venv .venv
.venv/bin/pip install -e ../tau-bench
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
{"type": "done"}
```

Only give the policy the messages and tool information. The expected action, labels, and clarification answer are for grading and should stay hidden. A confirmation counts as a user turn, but it is not a clarification question.

The examples are controlled versions of the original tasks. Some include item and payment IDs so the expected action is clear. The ambiguous examples leave out both the order choice and the requested change, so they test a fairly obvious kind of ambiguity. We have not run the model experiments yet; those need Sharada's policies and models.
