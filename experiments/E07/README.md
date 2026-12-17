# E07. Same color on another part

For a concept such as “black beak”, use identical positive images in both comparisons. One negative group lacks black on both the beak and the selected comparison part. The other lacks black on the beak but has it on that other part. Compare both AUROCs within the same eligible species.

Run `python run.py E07 --check` and then `python run.py E07` from the [repository root](../../README.md). This is the natural-image stress test. It requires no image editing.

Read `results/E07/e07_primary_pairs.csv` for Table 8. A negative hard-minus-control difference means the score discriminates less well in the second comparison. Eight combinations met the support thresholds in the report. A small change can also reflect weak performance on the easier comparison. The groups can differ in pose, background and colors on other parts.

[Predefined pairs](../../engines/E01_E02_E07/config/study.json) · [Group construction](../../engines/E01_E02_E07/src/ezpc_eval/cub.py) · [AUROC calculation](../../engines/E01_E02_E07/src/ezpc_eval/evaluate.py)
