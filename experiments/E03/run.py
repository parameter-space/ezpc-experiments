"""E03 uses cached E01 features and CUB labels only."""
from pipeline.core import Step


def build(p):
    engine = p.engines / "E03_E05" / "e03"
    out = p.out / "E03"
    rules = engine / "e03_rules.json"
    pairs = out / "e03_pairs.npz"
    main = out / "e03_truth_rate.json"
    args = ("--assets-dir", p.flat, "--cub-root", p.cub, "--eval-dir", p.evaluation,
            "--features", p.features)
    inputs = (rules, p.flat / "best_A.pth", p.flat / "RN50_classname_embs.pt",
              p.flat / "cub_classes.txt", p.features, p.evaluation / "image_results.npz",
              p.cub / "image_class_labels.txt", p.cub / "attributes/image_attribute_labels.txt")
    steps = []
    for name in ("truth_rate", "image_score_list", "within_species"):
        result = out / f"e03_{name}.json"
        extra, needed, outputs = (), inputs, (result,)
        if name != "image_score_list":
            extra = ("--config-dir", p.config)
            needed += (p.config / "vocabulary.txt",)
        if name == "truth_rate":
            extra += ("--pair-cache", pairs)
            outputs += (pairs,)
        steps.append(Step(f"E03 {name}", engine / f"e03_{name}.py",
                          (rules, result, *args, *extra), inputs=needed, outputs=outputs,
                          dirs=(out,), modules=("numpy", "torch")))
    supplement = out / "e03_correct_pairs.json"
    steps.append(Step("E03 supplementary correct pairs", engine / "e03_correct_pairs.py",
                      (pairs, supplement, "--check", main), inputs=(pairs, main),
                      outputs=(supplement,), dirs=(out,), modules=("numpy",)))
    return steps
