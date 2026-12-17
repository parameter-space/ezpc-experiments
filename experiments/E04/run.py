"""E04: localize named parts at the original and doubled input resolutions."""

from pipeline.core import Step


def build(p):
    engine = p.engines / "E04_E06"
    config = p.engines / "E00_E08" / "configs"
    inputs = (
        p.rn50, p.ckpt, p.emb / "RN50_concept_matrix.pt", p.emb / "splits/class_split.pt",
        p.cub / "images", p.cub / "images.txt", p.cub / "image_class_labels.txt",
        p.cub / "train_test_split.txt", p.cub / "bounding_boxes.txt", p.cub / "parts/part_locs.txt",
        p.cub / "attributes/image_attribute_labels.txt", p.attributes, engine / "rn50/utils.py",
        config / "cub_classes.txt", config / "cub_filtered.txt", config / "imagenet_filtered.txt",
    )
    steps = []
    for size, batch, folder in ((224, 64, "e04"), (448, 32, "e04_448")):
        out = p.out / "E04" / folder
        steps.append(Step(
            f"E04 localize parts at {size} pixels",
            engine / "xai/e04_localize.py",
            ("--ezpc_code", engine / "rn50", "--ezpc_assets", p.assets, "--cub_root", p.cub,
             "--ckpt", p.ckpt, "--device", p.device, "--out", out,
             "--size", size, "--batch", batch, "--examples", 4),
            env={"EZPC_EVAL_RN50": str(p.rn50), "EZPC_EVAL_ATTRIBUTES": str(p.attributes)},
            inputs=inputs,
            outputs=(out / "summary.json", out / "rows.json", out / "examples/examples.json"),
            dirs=(out,),
            modules=("numpy", "torch", "torchvision", "PIL", "clip", "ftfy", "regex", "tqdm", "packaging"),
        ))
    return steps
