# Do EZPC Concept Explanations Reflect Image-Specific Features?

This repository accompanies Team 2's CUB-200-2011 study of EZPC and CLIP RN50.
We ask whether the phrases that explain a species prediction fit the particular bird in the photograph.
For the main comparison, see [E03](experiments/E03/README.md). It keeps the displayed phrases fixed
and tests them against different images.

## Paper (preliminary version)

[Do EZPC Concept Explanations Reflect Image-Specific Features? (PDF)](paper/ezpc-image-specific-explanations-preliminary.pdf)

> **This is a temporary version of the paper, dated December 2026.** It has not been peer reviewed or formally
> published. The text, figures and numbers may change, and this file will be replaced when a newer version is ready.

## One computer, one command

Use Python 3.11 and a single CUDA-capable GPU for a full run. The launcher is Python only.
It runs the steps in sequence and does not submit jobs or download the dataset or weights.
From the repository root, preview the execution order before installing anything:

```sh
python run.py all --plan
```

1. Create an environment with `python -m venv .venv`. Activate it with
   `source .venv/bin/activate` on Linux or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell.
2. Install PyTorch and torchvision for your driver. For the CUDA 12.6 build:
   `python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126`.
   Then run `python -m pip install -r requirements.txt`. The launcher loads the bundled OpenAI CLIP source.
   A second EZPC checkout is unnecessary.
3. Place the [inputs](#inputs) under `data/` or copy [config.example.json](config.example.json)
   to `config.json` and set paths once. Relative JSON paths resolve from the JSON file's directory.
4. Check paths and packages first. Then run the full study **or** select experiment IDs.

```sh
python run.py all --check
python run.py all
```

For example, to run only the attribute and explanation tests in a separate output directory:

```sh
python run.py E01 E02 E03 E07 --out results/attributes
```

`--plan` lists the steps. `--check` checks paths, pinned file hashes, Python modules and CUDA availability where required.
Neither command runs inference. A run stops on failure and checks that each step wrote its expected files.
Use a fresh `--out` for another run. This argument is relative to the current working directory.
Avoid mixing a partially completed run with new settings.

## Experiments

The IDs below follow the [preliminary paper](#paper-preliminary-version). Each folder contains a short reading guide and a Python entry point used by
`run.py`. Raw scores, logs and tables stay in the output directory.

| ID | Question | First result to read under `results/` |
|---|---|---|
| [E00](experiments/E00/README.md) | Do CLIP and EZPC predict the same species? | `E00/e00_summary.md` |
| [E01](experiments/E01/README.md) | Does a concept score distinguish birds with and without the attribute within a species? | `E01/e01_primary_attributes.csv` |
| [E02](experiments/E02/README.md) | Does a present attribute rank higher in explanations for the true species? | `E02/e02_primary_phrases.csv` |
| [E03](experiments/E03/README.md) | Do the displayed phrases fit the original image better than its peers? | `E03/e03_truth_rate.json` |
| [E04](experiments/E04/README.md) | Does the explanation map peak near the named body part? | `E04/e04/summary.json` |
| [E05](experiments/E05/README.md) | Does covering the named part affect its concept score more than covering another part? | `E05/e05_result_all.json` |
| [E06](experiments/E06/README.md) | Does EZPC prefer the correct description of two part colors? | `E06/e06/summary.json` |
| [E07](experiments/E07/README.md) | Does the same color on another part confuse the concept score? | `E07/e07_primary_pairs.csv` |
| [E08](experiments/E08/README.md) | What changes when the prediction-preservation loss receives more weight? | `E08/e08_per_lambda.csv` |

E01, E02 and E07 share an extraction pass, probe fits, and a verification step that recomputes metrics
from saved scores. E03 and E05 use the same features and evaluation records. This work is done once per invocation
under `results/_shared/`. E08 also runs E00 to obtain its separate training-feature baseline. The
E00 and E01 extraction protocols serve different checks and are kept separate. E04 and E06 have no upstream
experiment dependency.

### Inputs

Get the [CUB-200-2011 archive](https://data.caltech.edu/records/65de6-vp158),
[released RN50 embeddings](https://huggingface.co/datasets/oonat/ezpc-embeddings/tree/fe6152c12f8afae56775d59f12b980ef7ab99d80/CUB-200-2011/embeddings),
[released checkpoint](https://huggingface.co/oonat/ezpc-checkpoints/resolve/898661b8f1f9a36ef47555df10d5eabc8fd3cdf7/checkpoints/CUB-200-2011_backbone_RN50_weight_5.0_epoch_10000_lr_0.01_bs_1000000/best_A.pth)
and [OpenAI RN50 weights](https://openaipublic.azureedge.net/clip/models/afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762/RN50.pt).
Use the official files with their original line endings. If using Git LFS, fetch the actual tensors.

```text
data/
  CUB_200_2011/
    images/  parts/  attributes/
    images.txt  train_test_split.txt  image_class_labels.txt  bounding_boxes.txt
  attributes.txt                      # may also be inside CUB_200_2011 or its attributes/ folder
  clip/RN50.pt
  ezpc/
    checkpoints/CUB-200-2011_backbone_RN50_weight_5.0_epoch_10000_lr_0.01_bs_1000000/best_A.pth
    CUB-200-2011/embeddings/
      RN50_classname_embs.pt  RN50_concept_matrix.pt
      RN50_test_embeddings.pt  test_ids.pt
      RN50_train_embeddings.pt  train_ids.pt
      splits/
        class_split.pt  seen_test_ids.pt
        RN50_seen_train_embs.pt  RN50_seen_test_embs.pt  RN50_unseen_test_embs.pt
```

To use existing files elsewhere, override `cub` (the directory containing `images.txt`), `assets`
(the parent of `CUB-200-2011/`), `ckpt` and `rn50` (files). You can keep unrelated inputs in their
default locations. No CUB photos, private settings, checkpoints, or result archives belong in Git.

### Reuse features on CPU

E01, E02 and E07 can read a complete, verified `features.npz` with its matching `features.json`,
CUB annotations and released tensors. Set `device` to `cpu` and `features` to the existing cache file.
Use a separate output folder. Fresh feature extraction for this group requires CUDA to preserve the
original half-precision normalization.

For E03 and E05 only, you can also reuse a matching evaluation directory. For example, after
a full run in `results/`, save this as `config.json` next to `run.py` and run `python run.py E03`:

```json
{
  "device": "cpu",
  "features": "results/_shared/features/features.npz",
  "evaluation": "results/_shared/evaluate",
  "out": "results/recheck"
}
```

E03 needs the image labels, class texts, A and matching feature and evaluation files. E05 also needs
the actual photos, weights, concept matrix and probe records. Keep the original custom data paths if needed.

## Interpreting and reproducing the numbers

- E00 normalizes the class text vectors. E03 uses their released scale. The extra
  `E00/text_normalization.json` holds all 200 candidate classes fixed and checks both choices.
- `E03/e03_correct_pairs.json` is an additional post-hoc check. It compares correctly classified images
  with other correctly classified images of the same species. Its intervals use species resampling.
  The main E03 intervals in Table 4 use image resampling.
- The original runs used different library versions, recorded in the engine READMEs.
  [requirements.txt](requirements.txt) targets one compatible environment and uses NumPy 1.x for the
  localization code. The complete GPU pipeline has not yet been validated in that exact environment.
  Different hardware and library versions can change floating-point values and close rankings.
- The root launcher covers the main analyses. Auxiliary scripts, earlier manual launchers and additional
  figure-generation tools are documented with their implementations under
  [E00/E08](engines/E00_E08/README.md), [E01/E02/E07](engines/E01_E02_E07/README.md),
  [E03/E05](engines/E03_E05/README.md), and [E04/E06](engines/E04_E06/README.md).
- Run the offline launcher tests with `python -m unittest discover -s tests`.
  Original metric and protocol tests remain in [the attribute engine](engines/E01_E02_E07/tests).

## Credits

[EZPC](https://github.com/oonat/ezpc) reference files and lists retain their
[license](engines/E00_E08/configs/LICENSE_EZPC). The local RN50 text helper is derived from
EZPC revision `f4fb366`. The bundled [OpenAI CLIP](engines/E01_E02_E07/third_party/CLIP/LICENSE)
and [reference sources](engines/E01_E02_E07/third_party/ORIGIN.md) retain their original notices.
