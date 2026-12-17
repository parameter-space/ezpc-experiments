# E01. Concept scores within a species

For each attribute, compare two photos of the same species, one labeled present and one labeled absent. Does the first receive a higher image score for that concept? The metric is within-species AUROC, counting a tie as half a win. A score of 0.5 means chance ordering. This comparison uses image scores before the class text contribution is applied.

Run `python run.py E01 --check` and then `python run.py E01` from the [repository root](../../README.md). A fresh run extracts CUB features with CLIP RN50 and fits the attribute classifiers using only training images of the seen species. Cached features can also be used.

Read `results/E01/e01_primary_attributes.csv` for Table 3. The report averages over 23 attributes after combining equivalent phrases. Compare the released A, the initial concept matrix Phi and the supervised linear reference. The reference measures information available to a linear classifier trained on attribute labels. It is not a theoretical maximum. Per-phrase and species-level results are in `e01_primary_phrases.csv` and `e01_species.csv`.

[Scoring and probes](../../engines/E01_E02_E07/src/ezpc_eval/scoring.py) · [Eligibility and aggregation](../../engines/E01_E02_E07/src/ezpc_eval/evaluate.py) · [CUB mapping](../../engines/E01_E02_E07/config/concepts.csv)
