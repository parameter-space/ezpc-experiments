# E04. Does the explanation map point to the named part?

For a phrase such as “black wings”, compare the map peak with the closest visible wing keypoint. PCK@0.2 counts peaks closer than one fifth of the bird box diagonal. The same test also scores the image center and box center.

From the repository root, configure the [shared inputs](../../README.md), then run

```sh
python run.py E04 --check
python run.py E04
```

This uses CUB images, part and color annotations, bounding boxes, the public split, concept matrix, checkpoint and local CLIP RN50 weights. The [phrase lists](../../engines/E00_E08/configs/) are included. Segmentation masks only add an optional overlap metric.

For Table 5, open `E04/e04/summary.json` under the output root and read `methods` for `concept_norm/A`, `concept_norm/phi` and the center baselines. The 448-pixel resolution check is in `E04/e04_448/`. Each folder includes `rows.json` and map examples. The reference analysis used 21,370 image-attribute pairs from 5,436 images.

See the [engine notes](../../engines/E04_E06/README.md) for the selection rules and map normalization.
