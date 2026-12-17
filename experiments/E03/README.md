# E03. Do the displayed phrases fit this particular bird?

Run `python run.py E03 --check` and then `python run.py E03` from the repository root.
For a cached CPU run set `device` to `cpu`, `features` to the E01 `features.npz`
file, and `evaluation` to its matching directory containing `image_results.npz`.
It reads two CUB label files, the vocabulary, `cub_classes.txt`, the released A and
the original class embeddings. It needs no photos or RN50 weights in this mode.

We keep each image's ten highest signed contributions to its predicted species.
The same list is checked against its own labels, all test images and other test
images of the same true species. The main rate counts bird-related phrases
covered by our rules. Uncovered slots do not count as mistakes.

Under `results/E03/`:

| File | What it reports |
|---|---|
| `e03_truth_rate.json` | Main comparison and per-phrase counts. See `slot_truth`, then `strict` or `lenient`, then `bird_related(KIND+WHOLE+PART)`. |
| `e03_image_score_list.json` | Alternative rankings using the image alone or the true species. |
| `e03_within_species.json` | Exploratory check on slots where labels vary within species. The ceiling holds phrase display counts fixed. |
| `e03_pairs.npz` | IDs, species, predictions, Top-10 indices and strict and lenient rule outcomes. |
| `e03_correct_pairs.json` | Supplementary post-hoc analysis below. |

## Supplementary check for misclassification

Keep an image only if EZPC predicts its species correctly and there is another
correctly predicted image of that species. Each displayed bird phrase is
checked against every other eligible peer, including peers that did not
display it. Each source slot has equal weight.

Rerun this check from the cache with NumPy alone, writing a separate result:

```text
python engines/E03_E05/e03/e03_correct_pairs.py results/E03/e03_pairs.npz results/E03/recheck.json --check results/E03/e03_truth_rate.json
```

The check verifies both pooled point estimates against the main analysis.
The supplementary intervals resample all 200 species in paired draws
(10,000 repeats, seed 2026), retaining zero counts for ineligible species.
The primary intervals resample images. On the original feature cache,
the strict gap was +1.0862 percentage points overall (34,464 slots) and
+1.2684 points for the correctly classified subset (2,661 images, 181 species,
15,465 slots). The latter measures only this selected subset.
