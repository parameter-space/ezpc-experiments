"""Supplementary E03 analysis from the NumPy cache written by e03_truth_rate.py."""
import argparse
import json
from pathlib import Path

import numpy as np


def summarize(sp, shown, labels, keep, draws):
    """Pool over displayed bird slots. Each slot compares to all other eligible peers."""
    n_classes = int(sp.max()) + 1
    counts = np.bincount(sp[keep], minlength=n_classes)
    if np.any(counts == 1):
        raise ValueError("A same-species control must be available for every retained image.")
    src, col = np.nonzero(shown & keep[:, None])
    if not len(src):
        raise ValueError("No eligible bird-related slots.")
    positives = np.zeros((n_classes, labels.shape[1]), dtype=int)
    np.add.at(positives, sp[keep], labels[keep])
    cls = sp[src]
    actual = labels[src, col].astype(float)
    peers = (positives[cls, col] - actual) / (counts[cls] - 1)

    # Paired bootstrap over entire species, preserving the slot denominator.
    per_sp = np.bincount(cls, weights=actual - peers, minlength=n_classes)
    slots = np.bincount(cls, minlength=n_classes)
    denom = slots[draws].sum(axis=1)
    valid = denom > 0
    if not np.any(valid):
        raise ValueError("No bootstrap draws contain eligible slots.")
    samples = per_sp[draws].sum(axis=1)[valid] / denom[valid]
    return {
        "slots": int(len(src)),
        "species_with_slots": int(np.count_nonzero(slots)),
        "original_rate": float(actual.mean()),
        "same_species_peer_rate": float(peers.mean()),
        "gap_pp": float(100 * (actual - peers).mean()),
        "gap_ci95_pp": (100 * np.quantile(samples, [.025, .975])).tolist(),
        "valid_resamples": int(valid.sum()),
    }


def compare(cache, repeats=10000, seed=2026):
    sp, pred = cache["species"].astype(int), cache["predictions"].astype(int)
    ids, top, cols = cache["image_ids"], cache["top10"], cache["columns"]
    n = len(ids)
    if (not n or np.unique(ids).size != n or np.unique(cols).size != len(cols)
            or sp.shape != (n,) or pred.shape != (n,) or top.shape != (n, 10)
            or np.any(np.diff(np.sort(top, axis=1), axis=1) == 0)):
        raise ValueError("Invalid IDs, columns or Top-10 rows in E03 cache.")
    species = np.unique(sp)
    if not np.array_equal(species, np.arange(len(species))) or not np.isin(pred, species).all():
        raise ValueError("Expected zero-based class indices and all test species.")
    shown = np.stack([(top == col).any(axis=1) for col in cols], axis=1)
    correct = pred == sp
    enough = np.bincount(sp[correct], minlength=len(species))[sp] >= 2
    draws = np.random.default_rng(seed).integers(len(species), size=(repeats, len(species)))
    result = {
        "scope": "Supplementary post-hoc E03 sensitivity analysis, bird-related slots only",
        "bootstrap": {"seed": seed, "repeats": repeats, "unit": "species",
                      "sampling_frame": "All test species, including clusters with zero eligible slots",
                      "species": int(len(species)), "interval": "paired percentile"},
        "correct_images": int(correct.sum()),
        "correct_without_correct_peer": int((correct & ~enough).sum()),
    }
    for group, keep in (("all", np.ones(n, bool)), ("correct_pairs", correct & enough)):
        row = {"images": int(keep.sum()), "species": int(np.unique(sp[keep]).size)}
        for criterion in ("strict", "lenient"):
            labels = cache[criterion]
            if labels.shape != shown.shape or labels.dtype != bool:
                raise ValueError(f"Invalid {criterion} rule evaluations.")
            row[criterion] = summarize(sp, shown, labels, keep, draws)
        result[group] = row
    return result


def check_pooled(result, main):
    """Compare point estimates only. The report resamples images for its intervals."""
    if result["all"]["images"] != main["n_images"]:
        raise ValueError("Image count differs from E03 main analysis.")
    for criterion in ("strict", "lenient"):
        ref = main["slot_truth"][criterion]["bird_related(KIND+WHOLE+PART)"]
        row = result["all"][criterion]
        if row["slots"] != ref["actual"]["slots"]:
            raise ValueError(f"{criterion} pooled slot count differs from E03.")
        np.testing.assert_allclose(
            [row["original_rate"], row["same_species_peer_rate"], row["gap_pp"] / 100],
            [ref["actual"]["rate"], ref["same_species_other_image_baseline"]["rate"],
             ref["actual_minus_same_species"]["rate"]], atol=1e-12, rtol=0,
            err_msg=f"{criterion} pooled estimates differ from E03")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--check", type=Path, help="Cross-check pooled values with e03_truth_rate.json")
    parser.add_argument("--repeats", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    with np.load(args.cache, allow_pickle=False) as cache:
        result = compare(cache, args.repeats, args.seed)
    if args.check:
        check_pooled(result, json.loads(args.check.read_text(encoding="utf-8")))
    result["pooled_check"] = "passed" if args.check else "not requested"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=2, allow_nan=False)
    args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
