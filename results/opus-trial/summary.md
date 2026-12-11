# Results: api (claude-opus-5-5)

## Overall

| policy | n | task_success_rate | wrong_action_rate | irreversible_error_rate | unnecessary_question_rate | clarification_rate | user_turns |
|---|---|---|---|---|---|---|---|
| prompted | 6 | 1.00 | 0.00 | 0.00 | 0.00 | 0.33 | 0.33 |

## By ambiguity type

| policy | group | n | task_success_rate | wrong_action_rate | irreversible_error_rate | unnecessary_question_rate | clarification_rate | user_turns |
|---|---|---|---|---|---|---|---|---|
| prompted | fully_specified | 2 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| prompted | requires_clarification | 2 | 1.00 | 0.00 | 0.00 | – | 1.00 | 1.00 |
| prompted | tool_resolvable | 2 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## By risk level

| policy | group | n | task_success_rate | wrong_action_rate | irreversible_error_rate | unnecessary_question_rate | clarification_rate | user_turns |
|---|---|---|---|---|---|---|---|---|
| prompted | high | 6 | 1.00 | 0.00 | 0.00 | 0.00 | 0.33 | 0.33 |
