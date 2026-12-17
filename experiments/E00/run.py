"""E00: test agreement on all classes, then vary only text normalization."""

from pathlib import Path

from pipeline.core import Step


def build(p):
    engine = p.engines / "E00_E08"
    config = engine / "configs"
    out = p.out / "E00"
    images = p.emb / "RN50_test_embeddings.pt"
    texts = p.emb / "RN50_classname_embs.pt"
    return [
        Step(
            "E00 agreement",
            engine / "code" / "e00_agreement.py",
            ("--cub_root", p.cub, "--official_root", p.assets, "--checkpoint", p.ckpt,
             "--config_dir", config, "--out_dir", out, "--clip_weights", p.rn50,
             "--device", p.device, "--num_workers", p.workers),
            inputs=(
                images, texts, p.ckpt, p.rn50, p.emb / "RN50_concept_matrix.pt",
                p.emb / "test_ids.pt", p.emb / "splits/class_split.pt",
                p.emb / "splits/RN50_seen_test_embs.pt", p.emb / "splits/RN50_unseen_test_embs.pt",
                p.emb / "splits/seen_test_ids.pt", p.cub / "images", p.cub / "images.txt",
                p.cub / "image_class_labels.txt", p.cub / "train_test_split.txt",
                config / "cub_classes.txt", config / "cub_filtered.txt", config / "imagenet_filtered.txt",
            ),
            outputs=(out / "e00_results.json", out / "e00_summary.md",
                     out / "ours_RN50_embeddings.pt", out / "per_image_official_gzsl.csv"),
            dirs=(out,),
            modules=("numpy", "torch", "torchvision", "PIL", "clip", "ftfy", "regex", "tqdm", "packaging"),
        ),
        Step(
            "E00 text normalization sensitivity",
            Path(__file__).resolve().with_name("check_text.py"),
            ("--emb", p.emb, "--checkpoint", p.ckpt, "--out", out / "text_normalization.json"),
            inputs=(images, texts, p.ckpt),
            outputs=(out / "text_normalization.json",),
            dirs=(out,),
            modules=("torch",),
        ),
    ]
