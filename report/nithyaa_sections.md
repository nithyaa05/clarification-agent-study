# Nithyaa's report draft

## Introduction

A customer-service agent should not guess when it does not know which order a customer means. Sometimes it can find the answer by looking up the customer's orders. Other times it needs to ask the customer. Our project tests when each choice makes sense and how often asking prevents mistakes.

## Related work

Yao et al.'s [τ-bench paper](https://proceedings.iclr.cc/paper_files/paper/2025/file/1b126cc38b8638e07bef37e7b2bb72bf-Paper-Conference.pdf) tests agents that talk to customers and use tools in retail and airline settings. It checks whether the agent reaches the correct final database state. We use its retail tasks and tools, then change the customer requests to focus on missing information.

Zhang et al.'s [CLAMBER paper](https://aclanthology.org/2024.acl-long.578/) studies whether language models notice ambiguous information requests and ask useful questions. It includes about 12,000 examples and a taxonomy of ambiguity types. CLAMBER helps motivate our question, while τ-bench lets us see the effect of a wrong action on an order.

## Dataset preparation

We picked 35 tasks from the τ-bench retail test set. Each selected task has one write action, no required written answer, and an order that belongs to the customer. We made three versions of each task: one with all needed details, one where the order can be found with a read-only lookup, and one where the customer has to clarify. This gives us 90 test examples and 15 calibration examples. The two sets use different customers.

We saved the expected action and labels in JSON for grading. The agent should never see them. We marked cancellations, returns, and exchanges as high risk because they change orders or refunds. The other selected changes are labeled low risk. This is our project's simple risk rule, not an official τ-bench label.

## Evaluation methodology

The agent starts with a fresh copy of the τ-bench retail database for every example. It can ask a question, use a read-only tool, or take an action. The simulated customer gives a fixed answer to the first clarification question. We stop when the agent finishes or reaches the turn limit. τ-bench's original reward checks whether the final database state is correct.

We measure task success, unnecessary questions, wrong actions, irreversible errors, extra user turns, and how often the agent asks. An unnecessary question is one asked on a fully specified or tool-resolvable task. A wrong action is a write call that does not match the expected action. An irreversible error is a wrong cancellation, return, or exchange call. We will also compare results by ambiguity type and risk level.

## Error analysis

We will fill in this section after the policy experiments. We should look at examples where the agent acted on the wrong order, asked when a lookup would have worked, or missed a needed question. We should report counts for each ambiguity type and risk level.

## Limitations

These are controlled examples, not natural customer conversations. Some requests include exact item and payment IDs, and the clarification cases leave out a lot of information. That may make them easier than real requests. Three examples come from each source task, so they are not fully independent. The risk labels are a simple rule. The simulated customer always gives one fixed answer and agrees to confirmation requests. Results from retail may not carry over to airline or general information questions.
