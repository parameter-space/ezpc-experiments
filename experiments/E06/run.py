"""E06: compare color assignments, word order and species names."""

from pipeline.core import Step


def build(p):
    engine = p.engines / "E04_E06"
    scripts = engine / "xai"
    out = p.out / "E06" / "e06"
    order = p.out / "E06" / "e06_order"
    args = ("--ezpc_code", engine / "rn50", "--ezpc_assets", p.assets, "--cub_root", p.cub,
            "--ckpt", p.ckpt, "--device", p.device)
    env = {"EZPC_EVAL_RN50": str(p.rn50), "EZPC_EVAL_ATTRIBUTES": str(p.attributes)}
    inputs = (
        p.rn50, p.ckpt, p.emb / "RN50_concept_matrix.pt", p.emb / "RN50_test_embeddings.pt",
        p.emb / "test_ids.pt", p.cub / "images.txt", p.cub / "image_class_labels.txt",
        p.cub / "train_test_split.txt", p.cub / "parts/part_locs.txt",
        p.cub / "attributes/image_attribute_labels.txt", p.attributes, engine / "rn50/utils.py",
    )
    split = p.emb / "splits/class_split.pt"
    modules = ("numpy", "torch", "torchvision", "PIL", "clip", "ftfy", "regex", "tqdm", "packaging")
    return [
        Step(
            "E06 test embedding alignment and phrase order", scripts / "e06_order.py",
            (*args, "--out", order), env=env, inputs=(*inputs, split, p.cub / "images"),
            outputs=(order / "summary.json", order / "rows.csv"), dirs=(order,), modules=modules,
        ),
        Step(
            "E06 bootstrap order effects", scripts / "e06_order_analysis.py",
            ("--res", order), inputs=(order / "rows.csv",),
            outputs=(order / "analysis.json", order / "part_pairs.csv"), modules=("numpy",),
        ),
        Step(
            "E06 swapped and absent colors", scripts / "e06_binding.py",
            (*args, "--out", out), env=env, inputs=(*inputs, split),
            outputs=(out / "summary.json", out / "rows.csv"), dirs=(out,), modules=modules,
        ),
        Step(
            "E06 single phrases and species names", scripts / "e06_sanity.py",
            (*args, "--out", out), env=env, inputs=(*inputs, p.emb / "RN50_classname_embs.pt"),
            outputs=(out / "sanity.json",), dirs=(out,), modules=modules,
        ),
    ]
