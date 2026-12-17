# E00. Prediction agreement

Do CLIP and EZPC choose the same bird species? Both models choose among all 200 species for every test image. Agreement includes cases where both predictions are wrong.

From the repository root, after setting up the [shared inputs](../../README.md):

```sh
python run.py E00 --check
python run.py E00
```

The [evaluation](../../engines/E00_E08/code/e00_agreement.py) uses the public RN50 embeddings and checkpoint. It also extracts features from CUB images to check the public test order and provide training features for E08. The main result uses unit-normalized class text vectors. The alternative candidate subsets in the engine are auxiliary comparisons.

Under the output root, see `E00/e00_results.json` at `sources.official.gzsl.all.vs_clip.ezpc.top1_agreement`, plus `per_image_official_gzsl.csv`. Keep `E00/ours_RN50_embeddings.pt` for E08.

## Additional check after the original analysis

[check_text.py](check_text.py) varies only the class text normalization, using CPU double precision for both conditions. On 5,794 public test embeddings, agreement was 81.7% after normalization and 84.0% with the released vectors as stored. Both use all 200 candidates. This does not establish which preprocessing was used for any specific published run.

The launcher saves this check to `E00/text_normalization.json`. To run just this comparison without CUB images or CLIP model weights, pass the embedding directory and checkpoint file directly:

```sh
python experiments/E00/check_text.py --emb path/to/CUB-200-2011/embeddings --checkpoint path/to/best_A.pth
```

See [input files and full metrics](../../engines/E00_E08/README.md).
