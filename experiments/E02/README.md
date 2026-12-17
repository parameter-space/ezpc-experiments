# E02. Does an attribute move up the explanation ranking?

Keep the true species fixed. For example, compare the rank of “a white throat” on photos labeled with and without a white throat. Multiply each image concept score by its class concept score, then rank the 5,077 signed contributions. The primary comparison uses positive class scores. Negative and zero scores are tabulated separately.

Run `python run.py E02 --check` and then `python run.py E02` from the [repository root](../../README.md). Combine IDs in one invocation to share the [feature and probe computation](../../pipeline/shared.py).

Read `results/E02/e02_primary_phrases.csv` for Figure 7. A positive absent-minus-present rank gap means that the phrase ranks higher when the attribute is present. Check the Top-10 inclusion rates separately. Rising from 1,000th to 100th still leaves the phrase off the displayed list. [E03](../E03/README.md) instead starts with the displayed phrases for the predicted species.

[Scoring](../../engines/E01_E02_E07/src/ezpc_eval/scoring.py) · [Within-species aggregation](../../engines/E01_E02_E07/src/ezpc_eval/evaluate.py)
