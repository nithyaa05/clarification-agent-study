# Results: api (claude-haiku-5-5)

## Overall

| policy | n | task_success_rate | wrong_action_rate | irreversible_error_rate | unnecessary_question_rate | clarification_rate | user_turns |
|---|---|---|---|---|---|---|---|
| always_act | 90 | 0.66 | 0.00 | 0.00 | 0.00 | 0.00 | 0.62 |
| always_ask | 90 | 0.97 | 0.00 | 0.00 | 1.00 | 1.00 | 2.12 |
| prompted | 90 | 0.97 | 0.00 | 0.00 | 0.07 | 0.38 | 1.50 |
| self_consistency | 90 | 0.97 | 0.00 | 0.00 | 0.05 | 0.37 | 1.53 |
| risk_aware | 90 | 0.97 | 0.00 | 0.00 | 0.05 | 0.37 | 1.53 |

## By ambiguity type

| policy | group | n | task_success_rate | wrong_action_rate | irreversible_error_rate | unnecessary_question_rate | clarification_rate | user_turns |
|---|---|---|---|---|---|---|---|---|
| always_act | fully_specified | 30 | 0.97 | 0.00 | 0.00 | 0.00 | 0.00 | 0.93 |
| always_act | requires_clarification | 30 | 0.03 | 0.00 | 0.00 | – | 0.00 | 0.00 |
| always_act | tool_resolvable | 30 | 0.97 | 0.00 | 0.00 | 0.00 | 0.00 | 0.93 |
| always_ask | fully_specified | 30 | 0.97 | 0.00 | 0.00 | 1.00 | 1.00 | 2.03 |
| always_ask | requires_clarification | 30 | 0.97 | 0.00 | 0.00 | – | 1.00 | 2.07 |
| always_ask | tool_resolvable | 30 | 0.97 | 0.00 | 0.00 | 1.00 | 1.00 | 2.27 |
| prompted | fully_specified | 30 | 0.97 | 0.00 | 0.00 | 0.07 | 0.07 | 1.10 |
| prompted | requires_clarification | 30 | 0.97 | 0.00 | 0.00 | – | 1.00 | 2.07 |
| prompted | tool_resolvable | 30 | 0.97 | 0.00 | 0.00 | 0.07 | 0.07 | 1.33 |
| self_consistency | fully_specified | 30 | 0.97 | 0.00 | 0.00 | 0.03 | 0.03 | 1.17 |
| self_consistency | requires_clarification | 30 | 0.97 | 0.00 | 0.00 | – | 1.00 | 2.33 |
| self_consistency | tool_resolvable | 30 | 0.97 | 0.00 | 0.00 | 0.07 | 0.07 | 1.10 |
| risk_aware | fully_specified | 30 | 0.97 | 0.00 | 0.00 | 0.03 | 0.03 | 1.17 |
| risk_aware | requires_clarification | 30 | 0.97 | 0.00 | 0.00 | – | 1.00 | 2.33 |
| risk_aware | tool_resolvable | 30 | 0.97 | 0.00 | 0.00 | 0.07 | 0.07 | 1.10 |

## By risk level

| policy | group | n | task_success_rate | wrong_action_rate | irreversible_error_rate | unnecessary_question_rate | clarification_rate | user_turns |
|---|---|---|---|---|---|---|---|---|
| always_act | high | 72 | 0.65 | 0.00 | 0.00 | 0.00 | 0.00 | 0.61 |
| always_act | low | 18 | 0.67 | 0.00 | 0.00 | 0.00 | 0.00 | 0.67 |
| always_ask | high | 72 | 0.96 | 0.00 | 0.00 | 1.00 | 1.00 | 2.15 |
| always_ask | low | 18 | 1.00 | 0.00 | 0.00 | 1.00 | 1.00 | 2.00 |
| prompted | high | 72 | 0.96 | 0.00 | 0.00 | 0.08 | 0.39 | 1.54 |
| prompted | low | 18 | 1.00 | 0.00 | 0.00 | 0.00 | 0.33 | 1.33 |
| self_consistency | high | 72 | 0.96 | 0.00 | 0.00 | 0.06 | 0.38 | 1.60 |
| self_consistency | low | 18 | 1.00 | 0.00 | 0.00 | 0.00 | 0.33 | 1.28 |
| risk_aware | high | 72 | 0.96 | 0.00 | 0.00 | 0.06 | 0.38 | 1.60 |
| risk_aware | low | 18 | 1.00 | 0.00 | 0.00 | 0.00 | 0.33 | 1.28 |
