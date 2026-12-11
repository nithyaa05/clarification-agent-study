# Results: open (Qwen/Qwen2.5-7B-Instruct)

## Overall

| policy | n | task_success_rate | wrong_action_rate | irreversible_error_rate | unnecessary_question_rate | clarification_rate | user_turns |
|---|---|---|---|---|---|---|---|
| always_act | 90 | 0.31 | 0.06 | 0.04 | 0.00 | 0.00 | 0.00 |
| always_ask | 90 | 0.56 | 0.00 | 0.00 | 0.70 | 0.77 | 0.81 |
| prompted | 90 | 0.62 | 0.01 | 0.01 | 0.22 | 0.44 | 0.44 |
| self_consistency | 90 | 0.41 | 0.02 | 0.01 | 0.07 | 0.11 | 0.11 |
| risk_aware | 90 | 0.41 | 0.02 | 0.01 | 0.07 | 0.11 | 0.11 |

## By ambiguity type

| policy | group | n | task_success_rate | wrong_action_rate | irreversible_error_rate | unnecessary_question_rate | clarification_rate | user_turns |
|---|---|---|---|---|---|---|---|---|
| always_act | fully_specified | 30 | 0.87 | 0.13 | 0.13 | 0.00 | 0.00 | 0.00 |
| always_act | requires_clarification | 30 | 0.03 | 0.03 | 0.00 | – | 0.00 | 0.00 |
| always_act | tool_resolvable | 30 | 0.03 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| always_ask | fully_specified | 30 | 0.73 | 0.00 | 0.00 | 0.97 | 0.97 | 1.10 |
| always_ask | requires_clarification | 30 | 0.90 | 0.00 | 0.00 | – | 0.90 | 0.90 |
| always_ask | tool_resolvable | 30 | 0.03 | 0.00 | 0.00 | 0.43 | 0.43 | 0.43 |
| prompted | fully_specified | 30 | 0.93 | 0.03 | 0.03 | 0.00 | 0.00 | 0.00 |
| prompted | requires_clarification | 30 | 0.90 | 0.00 | 0.00 | – | 0.90 | 0.90 |
| prompted | tool_resolvable | 30 | 0.03 | 0.00 | 0.00 | 0.43 | 0.43 | 0.43 |
| self_consistency | fully_specified | 30 | 0.97 | 0.03 | 0.03 | 0.00 | 0.00 | 0.00 |
| self_consistency | requires_clarification | 30 | 0.23 | 0.00 | 0.00 | – | 0.20 | 0.20 |
| self_consistency | tool_resolvable | 30 | 0.03 | 0.03 | 0.00 | 0.13 | 0.13 | 0.13 |
| risk_aware | fully_specified | 30 | 0.97 | 0.03 | 0.03 | 0.00 | 0.00 | 0.00 |
| risk_aware | requires_clarification | 30 | 0.23 | 0.00 | 0.00 | – | 0.20 | 0.20 |
| risk_aware | tool_resolvable | 30 | 0.03 | 0.03 | 0.00 | 0.13 | 0.13 | 0.13 |

## By risk level

| policy | group | n | task_success_rate | wrong_action_rate | irreversible_error_rate | unnecessary_question_rate | clarification_rate | user_turns |
|---|---|---|---|---|---|---|---|---|
| always_act | high | 72 | 0.35 | 0.03 | 0.01 | 0.00 | 0.00 | 0.00 |
| always_act | low | 18 | 0.17 | 0.17 | 0.17 | 0.00 | 0.00 | 0.00 |
| always_ask | high | 72 | 0.57 | 0.00 | 0.00 | 0.77 | 0.81 | 0.86 |
| always_ask | low | 18 | 0.50 | 0.00 | 0.00 | 0.42 | 0.61 | 0.61 |
| prompted | high | 72 | 0.62 | 0.01 | 0.01 | 0.27 | 0.47 | 0.47 |
| prompted | low | 18 | 0.61 | 0.00 | 0.00 | 0.00 | 0.33 | 0.33 |
| self_consistency | high | 72 | 0.42 | 0.01 | 0.01 | 0.08 | 0.12 | 0.12 |
| self_consistency | low | 18 | 0.39 | 0.06 | 0.00 | 0.00 | 0.06 | 0.06 |
| risk_aware | high | 72 | 0.42 | 0.01 | 0.01 | 0.08 | 0.12 | 0.12 |
| risk_aware | low | 18 | 0.39 | 0.06 | 0.00 | 0.00 | 0.06 | 0.06 |
