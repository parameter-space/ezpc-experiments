# E05. Does covering a named part change its concept score?

From the repository root, run `python run.py E05 --check` and then
`python run.py E05`. Use an extracted local CUB-200-2011 dataset, RN50 weights,
the released EZPC tensors, and the shared E01 features, image results and probe
training record. Fresh E01 extraction requires CUDA. With E01 outputs already
cached, E05 can run on CPU, though occlusion takes longer.

The pilot checks that intact photos reproduce their cached features.
The full run covers each visible part with the image's mean color and repeats
with blur. A control part must lie at least two mask radii away. We compare
the drop for the named part with the average drop for the controls, then
compare that difference between photos with and without the attribute.

Look under `results/E05/`:

| File | What to inspect |
|---|---|
| `data_manifest.json`, `run_log.json`, `gate_report.json` | Input checks, pilot, execution and feature agreement. |
| `e05_result_all.json`, `e05_decision_all.json` | Main results and fixed decision rule. Start with mean fill and the within-species comparison. |
| Files ending in `_excl70.json` or `_excl_lowgate.json` | Sensitivity to removing design examples or images below cosine 0.9995, respectively. |
| `reanalysis/e05_reanalysis_full.json` | Exploratory per-phrase comparisons. |
| `eye_exclusion/e05_eye_exclusion.json` | Exploratory analysis excluding red and yellow eyes. |

Extraction chunks are saved in `work/`. For another run, choose a fresh
directory with `--out`. A mask can cover neighboring parts, so a response
does not isolate the precise pixels responsible.
