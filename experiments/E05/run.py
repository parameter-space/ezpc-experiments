"""E05 runs entirely from local files and the shared E01 results."""
from pipeline.core import Step


def build(p):
    engine = p.engines / "E03_E05"
    scripts, study = engine / "scripts", engine / "e05"
    out = p.out / "E05"
    work = out / "work"
    manifest = work / "data_manifest.json"
    full = work / "full"
    chunks = tuple(full / f"chunk_{i:05d}.npz" for i in range(0, 5794, 200))
    reanalysis = out / "reanalysis" / "e05_reanalysis_full.json"
    eye = out / "eye_exclusion" / "e05_eye_exclusion.json"
    env = {
        "CUB_ROOT": str(p.cub), "EZPC_ASSETS": str(p.flat), "EZPC_RN50": str(p.rn50),
        "E01_OUTPUT_DIR": str(p.evaluation), "E01_FEATURES": str(p.features),
        "EZPC_CONFIG_DIR": str(p.config), "EZPC_WORK_DIR": str(work),
        "EZPC_LOCAL_ONLY": "1", "EZPC_E05_DEVICE": p.device,
        "EZPC_REANALYSIS_EMB": str(full),
    }
    cpu = {**env, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
           "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    assets = (p.flat / "best_A.pth", p.flat / "RN50_concept_matrix.pt",
              p.flat / "RN50_classname_embs.pt", p.rn50, p.features,
              p.evaluation / "image_results.npz", p.evaluation / "probe_training.json")
    data = tuple(p.cub / rel for rel in ("images", "images.txt", "parts/part_locs.txt",
                 "attributes/image_attribute_labels.txt", "bounding_boxes.txt", "train_test_split.txt"))
    inputs = (*assets, *data, scripts / "common_paths.py", p.config / "study.json",
              p.config / "concepts.csv")
    main_scripts = tuple(study / name for name in (
        "pilot64_ids.txt", "pilot70_ids.txt", "e05_decision_rule.json",
        "e05_extract.py", "e05_analyze.py", "e05_decision.py",
    )) + tuple(scripts / name for name in (
        "extract_record_only.py", "filter_chunks.py", "gate_report.py",
    ))
    results = tuple(out / f"e05_{kind}_{group}.json"
                    for group in ("all", "excl70", "excl_lowgate") for kind in ("result", "decision"))
    cpu_inputs = (*inputs, full / "config.json", *chunks, study / "e05_reanalysis.py")
    modules = ("numpy", "torch", "sklearn")
    return [
        Step("E05 verify local inputs", scripts / "prep_data.py", (out,), env=env,
             inputs=inputs, outputs=(manifest, work / "file_list.tsv", out / "data_manifest.json"),
             dirs=(out, work)),
        Step("E05 pilot, occlusion and decisions", scripts / "run_e05.py", (out,),
             env=cpu if p.device == "cpu" else env, inputs=(*inputs, manifest, *main_scripts),
             outputs=(out / "run_log.json", out / "pilot64_result.json", out / "gate_report.json",
                      *results, full / "config.json", *chunks), dirs=(out, work),
             modules=(*modules, "torchvision", "PIL")),
        Step("E05 phrase-level reanalysis", scripts / "run_reanalysis.py", (reanalysis.parent,),
             env=cpu, inputs=cpu_inputs, outputs=(reanalysis, reanalysis.parent / "reanalysis_log.json"),
             dirs=(reanalysis.parent,), modules=modules),
        Step("E05 exploratory eye-color exclusion", scripts / "run_eye_exclusion.py",
             (eye.parent, reanalysis), env=cpu, inputs=(*cpu_inputs, study / "e05_eye_exclusion.py", reanalysis),
             outputs=(eye, eye.parent / "eye_exclusion_log.json"), dirs=(eye.parent,), modules=modules),
    ]
