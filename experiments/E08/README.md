# E08. Prediction preservation and attribute discrimination

Does increasing the weight of the prediction-preservation loss improve agreement with CLIP at the cost of attribute discrimination?

From the repository root, after setting up the [shared inputs](../../README.md):

```sh
python run.py E08 --check
python run.py E08
```

This run requires [E00](../E00/README.md) features for the supervised baseline. The [sweep](../../engines/E00_E08/code/e08_lambda_sweep.py) trains eight matrices for 10,000 epochs each on the same released training embeddings. The weights are 0, 0.01, 0.1, 1, 5, 10, 100 and 1000. A GPU is recommended.

Read `E08/e08_per_lambda.csv` for agreement and within-species AUROC. In `E08/e08_results.json`, check `checks.train_alignment` and `checks.lam5_reproduces_official`. The launcher requires the full public training embeddings and labels for the alignment check. We could not verify their image order in our study, so the probe used directly extracted E00 features. The sweep still uses the released seen-species file throughout.

Compare AUROC **within E08**. Its attribute set, label filters and weighting of within-species pairs differ from E01. See [input files and metric definitions](../../engines/E00_E08/README.md).
