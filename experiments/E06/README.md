# E06. Can the score tell which part has which color?

Compare “a red crown, black wings” with descriptions that swap the colors or use colors absent from the image labels. Each description is scored in both phrase orders before averaging.

From the repository root, configure the [shared inputs](../../README.md), then run

```sh
python run.py E06 --check
python run.py E06
```

This uses the public CUB test embeddings and labels, class-name embeddings, concept matrix, split, checkpoint, local CLIP RN50 weights and CUB annotations. The first step checks species-label order and re-encodes the first 32 images to spot-check the cache. The reference analysis used 40,468 pairs from 4,880 images.

For Table 7, read the first entry of each `ci` array in the following files under the output root. The other two entries give the 95% interval. Replace `A` with `clip` or `phi` for the baselines.

| File | Key |
|---|---|
| `E06/e06/summary.json` | `list/A/swap_avg/all`, `list/A/ctrl1_avg/all`, `list/A/ctrl2_avg/all` |
| `E06/e06/sanity.json` | `A/S4_classname` (pairwise comparison with other species) |
| `E06/e06_order/analysis.json` | `list/A/verdict_flip_mean/all`, `list/A/flip_the_mean/all` |

The [engine notes](../../engines/E04_E06/README.md) also describe extra template and crop checks outside the main run.
