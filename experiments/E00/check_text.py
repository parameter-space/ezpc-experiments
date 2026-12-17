"""Post-hoc check: change class-text normalization only, holding all 200 candidates fixed."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F


@torch.no_grad()
def compare(images, texts, matrix):
    # Use the same precision in both arms to reduce near-tie rounding effects.
    images = F.normalize(images.double(), dim=1)
    texts = texts.double()
    matrix = matrix.double()
    image_concepts = images @ matrix
    result = {"n_images": len(images), "n_candidates": len(texts), "precision": "float64"}
    for key, t in (("normalized", F.normalize(texts, dim=1)), ("as_released", texts)):
        clip = (images @ t.T).argmax(dim=1)
        ezpc = (image_concepts @ (matrix.T @ t.T)).argmax(dim=1)
        count = (clip == ezpc).sum().item()
        result[key] = {"n_agree": count, "agreement": count / len(images)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emb", type=Path, required=True, help="CUB-200-2011/embeddings folder")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Released best_A.pth")
    parser.add_argument("--out", type=Path, help="Optional JSON output file")
    args = parser.parse_args()

    def load(path, shape):
        value = torch.load(path, map_location="cpu", weights_only=True)
        if tuple(value.shape) != shape:
            raise ValueError(f"{path}: expected shape {shape}, got {tuple(value.shape)}")
        return value

    metrics = compare(
        load(args.emb / "RN50_test_embeddings.pt", (5794, 1024)),
        load(args.emb / "RN50_classname_embs.pt", (200, 1024)),
        load(args.checkpoint, (1024, 5077)),
    )
    data = json.dumps(metrics, indent=2)
    print(data)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(data + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
