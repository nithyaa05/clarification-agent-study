# Nithyaa's report sections

## Introduction

Tool-using assistants can make costly mistakes when a user's request leaves a target or action unspecified. The practical decision is whether the assistant has enough information to act, can resolve missing information through a read-only lookup, or must ask the user. This study measures the tradeoff between extra user turns and incorrect retail actions under these three conditions.

## Related work

τ-bench (Yao et al., ICLR 2025) evaluates customer-service agents in realistic retail and airline settings with user simulation, domain policies, and database-backed tools. It grades whether the final database state and required outputs match an annotated task. Its original tasks primarily measure overall task completion; this project adds controlled ambiguity variants to isolate when clarification is appropriate. Source: https://proceedings.iclr.cc/paper_files/paper/2025/file/1b126cc38b8638e07bef37e7b2bb72bf-Paper-Conference.pdf

CLAMBER (Zhang et al., ACL 2024) provides a taxonomy and roughly 12,000 examples for ambiguity detection and clarifying-question quality in information-seeking queries. It reports that tested LLMs struggle with both recognizing ambiguity and producing useful questions. Its setting complements τ-bench: the former focuses on information needs, while the latter supplies actionable tools and observable consequences. Source: https://aclanthology.org/2024.acl-long.578/

## Dataset preparation

We selected 35 source tasks from the pinned τ-bench retail test split. Each has one write action, no required textual output, an owned order in the original database, another order belonging to the same user, and a unique four-digit order suffix for read-only resolution. Thirty source tasks generate 90 test cases and five source tasks generate 15 calibration cases. Calibration users do not appear in the test set. We keep each task's original success condition.

For each source task, a fully specified prompt names the complete order and requested change. A tool-resolvable prompt gives the order's unique suffix, which can be found through the user's order list. A clarification-required prompt names two owned orders but withholds which order and which change; the simulator reveals the full intended request when asked. Each record stores the source task index, expected write action, risk level, and label evidence. Cancel, return, and exchange actions are labeled high risk because they create material order or refund changes; pending-order modifications are labeled low risk. These labels are a study heuristic, not a τ-bench policy classification.

## Evaluation methodology

The environment starts from a fresh copy of the official retail database for each episode. All policies share the same tool definitions and `decide(messages, tools, model)` interface. The evaluator executes lookups, actions, and questions until the policy finishes or reaches the fixed turn limit. Task success uses τ-bench's original final-state reward. The ground-truth action and clarification answer remain hidden from the policy.

Metrics are computed per episode and then averaged: success rate; unnecessary-question rate over fully specified and tool-resolvable cases; wrong-action rate over all cases; irreversible-error rate over all cases; mean additional user responses; and clarification rate over all cases. An incorrect action is a write tool call whose name or arguments differ from the annotated write action. An irreversible error is such a call to cancellation, return, or exchange. Confirmation prompts count toward user turns but not clarification rate. Results can be grouped by ambiguity type and risk level with `metrics.by_group`.

## Error analysis

Pending experiments: inspect episodes with wrong writes, unnecessary clarifications, missed clarifications, and unsuccessful final states. Report counts by ambiguity type and risk level. Compare whether errors cluster around order resolution, item selection, payment method, or policy-required confirmation. Do not infer model findings before the 900 planned episodes are run.

## Limitations

The generated prompts are controlled and explicit, including item and payment identifiers, so they are less natural than many customer requests. The clarification-required class withholds both target and operation and may be easier to detect than subtle linguistic ambiguity. Several variants share a source task, so uncertainty estimates must cluster by source task rather than treating all 90 cases as independent. The risk label is heuristic, and the irreversible metric covers specified write-tool categories rather than every harmful outcome. The deterministic user gives one answer and always confirms confirmation requests; it does not model misunderstanding or refusal. Results from retail cannot automatically generalize to airline or CLAMBER's information-seeking cases.
