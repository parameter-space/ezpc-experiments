"""One feature and probe computation for all consumers, independent of request order."""
from .core import Step


def stages(p, selected):
    shared_ids = {"E01", "E02", "E07"}
    want_tables = bool(shared_ids.intersection(selected))
    if not (want_tables or {"E03", "E05"}.intersection(selected)):
        return []
    if want_tables and p.cached_evaluation:
        raise ValueError("External evaluation is for E03/E05 only. Remove 'evaluation' to rebuild the tables.")
    compute = not p.cached_evaluation
    extract = compute and not p.cached_features
    b = p.engines / "E01_E02_E07"
    helper = p.root / "pipeline/prepare.py"
    files = {
        "best_A.pth": p.ckpt,
        "RN50_classname_embs.pt": p.emb / "RN50_classname_embs.pt",
        "cub_classes.txt": p.engines / "E00_E08/configs/cub_classes.txt",
    }
    if compute or "E05" in selected:
        files["RN50_concept_matrix.pt"] = p.emb / "RN50_concept_matrix.pt"
    if compute:
        files["class_split.pt"] = p.emb / "splits/class_split.pt"
        for name in ("images.txt", "image_class_labels.txt", "train_test_split.txt",
                     "parts/part_locs.txt", "attributes/image_attribute_labels.txt"):
            files["cub_metadata/" + name] = p.cub / name
        files["cub_metadata/attributes/attributes.txt"] = p.attributes
    if extract:
        files["clip/RN50.pt"] = p.rn50
    # Copy only the inputs required by the flat-file readers. No downloads.
    outputs = tuple(p.flat / name for name in files)
    args = tuple(x for pair in zip(files.values(), outputs) for x in pair)
    steps = [Step("Stage shared inputs", helper, args, inputs=tuple(files.values()),
                  outputs=outputs, dirs=(p.flat,))]
    if not compute:
        return steps

    runner = p.root / "pipeline/attributes.py"
    args = (p.cub, p.flat, p.features.parent, p.evaluation, p.device, p.workers, p.threads)
    if extract:
        steps.append(Step("Extract CUB RN50 features", runner, ("extract", *args),
                          inputs=(*outputs, p.cub / "images"),
                          outputs=(p.features, p.features.with_suffix(".json")),
                          modules=("torch", "torchvision", "numpy", "clip", "ftfy",
                                   "regex", "tqdm", "packaging", "PIL")))
    names = ["image_results.npz", "probe_training.json", "run_manifest.json"]
    if want_tables:
        names.extend(["e01.csv", "e02.csv", "e07.csv", "e01_A_vs_Phi.csv",
                      "e01_species.csv", "e02_species.csv", "e07_species.csv"])
    steps.append(Step("Fit probes and score E01 E02 E07", runner, ("evaluate", *args),
                      inputs=(*outputs, p.features, p.features.with_suffix(".json")),
                      outputs=tuple(p.evaluation / name for name in names),
                      modules=("numpy", "torch", "PIL", "sklearn", "scipy")))
    if want_tables:
        checked = p.shared / "checked"
        steps.append(Step("Verify attribute tables from saved scores",
                          b / "tools/recompute_results.py", ("--evaluation", p.evaluation, "--output", checked),
                          inputs=(p.evaluation / "run_manifest.json", p.evaluation / "image_results.npz"),
                          outputs=tuple(checked / n for n in ("e01_primary_attributes.csv", "e01_primary_phrases.csv",
                                        "e02_primary_phrases.csv", "e07_primary_pairs.csv", "verification.json",
                                        "metrics_summary.csv")), modules=("numpy",)))
    return steps


def tables(p, name, files):
    folder = p.out / name
    pairs = []
    for filename in files:
        origin = p.shared / "checked" if "_primary_" in filename else p.evaluation
        pairs.append((origin / filename, folder / filename))
    return [Step(name + " result tables", p.root / "pipeline/prepare.py",
                 tuple(arg for pair in pairs for arg in pair),
                 inputs=tuple(i for i, _ in pairs), outputs=tuple(o for _, o in pairs), dirs=(folder,))]
