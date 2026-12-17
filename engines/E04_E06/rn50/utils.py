"""RN50-only subset of oonat/ezpc utils.py (f4fb366), used by the local runner.

Adapted from _load_concept_names, _encode_text and get_text_embs. MIT license
and the original CUB and ImageNet lists are in ../../E00_E08/configs/.
"""
from pathlib import Path

import clip
import torch
import torch.nn.functional as F


def load_dataset_config(dataset_root, dataset_name):
    # The public embedding release omits the config files. Use the same lists as E00.
    if dataset_name != "CUB-200-2011":
        raise ValueError(f"Expected CUB-200-2011, got {dataset_name}")
    config = Path(__file__).resolve().parents[2] / "E00_E08" / "configs"

    def lines(name):
        return (config / name).read_text(encoding="utf-8").splitlines()

    classes = lines("cub_classes.txt")
    concepts = sorted(set(lines("cub_filtered.txt") + lines("imagenet_filtered.txt")))
    if len(classes) != 200 or len(concepts) != 5077:
        raise ValueError("Expected 200 CUB classes and 5,077 EZPC concepts")
    return classes, concepts


@torch.no_grad()
def _encode_text(model, texts, backbone, tokenizer, device, batch_size=512):
    if backbone != "RN50" or tokenizer is not None:
        raise ValueError("The local runner supports OpenAI CLIP RN50 only")
    batches = []
    for start in range(0, len(texts), batch_size):
        tokens = clip.tokenize(texts[start:start + batch_size]).to(device)
        batches.append(model.encode_text(tokens))
    # EZPC normalizes in the encoder's precision before converting to float32.
    return F.normalize(torch.cat(batches, dim=0), dim=1).float().detach()


def get_text_embs(model, str_list, backbone, tokenizer, device):
    texts = [f"a photo of {phrase}" for phrase in str_list]
    return _encode_text(model, texts, backbone, tokenizer, device)
