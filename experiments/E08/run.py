"""E08: fit the eight loss weights and evaluate the probe using E00 features."""

from pipeline.core import Step


def build(p):
    engine = p.engines / "E00_E08"
    config = engine / "configs"
    out = p.out / "E08"
    extracted = p.out / "E00" / "ours_RN50_embeddings.pt"
    return [
        Step(
            "E08 lambda sweep",
            engine / "code" / "e08_lambda_sweep.py",
            ("--cub_root", p.cub, "--official_root", p.assets, "--checkpoint", p.ckpt,
             "--config_dir", config, "--out_dir", out, "--ours_embs", extracted, "--device", p.device),
            inputs=(
                extracted, p.ckpt, p.emb / "RN50_classname_embs.pt", p.emb / "RN50_concept_matrix.pt",
                p.emb / "RN50_test_embeddings.pt", p.emb / "test_ids.pt", p.emb / "splits/class_split.pt",
                p.emb / "splits/RN50_seen_train_embs.pt", p.emb / "RN50_train_embeddings.pt",
                p.emb / "train_ids.pt", p.cub / "images.txt", p.cub / "image_class_labels.txt",
                p.cub / "train_test_split.txt", p.cub / "attributes/image_attribute_labels.txt", p.attributes,
                config / "cub_classes.txt", config / "cub_filtered.txt", config / "imagenet_filtered.txt",
            ),
            outputs=(out / "e08_results.json", out / "e08_summary.md", out / "e08_per_lambda.csv",
                     out / "e08_per_concept.csv", out / "e08_per_image_preds.csv", out / "concept_attr_map.csv"),
            dirs=(out,),
            modules=("numpy", "torch", "scipy"),
        ),
    ]
