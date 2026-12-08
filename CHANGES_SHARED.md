# Changes to shared files

Changes to `dataset.py`, `simulator.py`, `evaluate.py`, `metrics.py` and `data/`, for review.

## Phase 1

### evaluate.py
| What changed | Why |
|---|---|
| `policy.decide()` may return a `policies.Decision` object (`Action`, `Lookup`, `Question`, `Respond`); `normalize_decision()` converts it to the existing dict form. Dict decisions still work, so the existing tests pass unchanged. | The project spec fixes `decide()` to return these four types. |
| New terminal decision `{"type": "respond", "content": ...}` (from `Respond`). It ends the episode. It is recorded in `actions` as `respond` but **not** sent to `SimulatedUser`. | A final answer must not reveal the clarification answer or count as a user turn. `metrics.py` already ignores `respond` actions when it looks for writes. |
| The transcript is now in OpenAI chat format. A tool call is an assistant message with `tool_calls` followed by a `tool` message with the matching `tool_call_id`. A question is assistant text followed by the user's reply. Previously the assistant turn was `json.dumps(decision)` and tool results were `tool` messages without ids. | Real APIs reject `tool` messages that don't answer a preceding tool call. |
| `MAX_TURNS = 12` module constant, used as the default for `run_episode` and `run_dataset`. | The spec asks for one turn limit, defined once in evaluate.py and reused everywhere. The value is unchanged. |
| `turn_limit_reached` is now true only when the loop ran out of turns without a terminal decision. Previously it was `len(actions) >= max_turns`, which was true for an episode that finished normally on its 12th turn and false for an episode that hit the limit through `done`. | Bug fix. |
| The episode result also includes `decisions` (each decision as a dict) and `transcript` (the messages). | Needed for the failure-case dump and so every reported number traces back to a log. |

No changes to `dataset.py`, `simulator.py`, `metrics.py` or `data/`.
