"""Run the numbered experiments from the final report, locally and sequentially."""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from pipeline.core import IDS, Paths
from pipeline.shared import stages


def plan(p, requested):
    ids = set(requested)
    if "E08" in ids:
        ids.add("E00")
    steps = stages(p, ids)
    for name in IDS:
        if name in ids:
            steps.extend(importlib.import_module(f"experiments.{name}.run").build(p))
    return steps


def environment(p):
    bundle = p.engines / "E01_E02_E07"
    paths = [str(p.root), str(bundle / "src"), str(bundle / "third_party/CLIP")]
    env = dict(os.environ)
    # A user's shell may still contain overrides from one of the legacy launchers.
    for key in list(env):
        if key.startswith(("EZPC_", "E01_", "E05_")):
            env.pop(key)
    env.update(PYTHONPATH=os.pathsep.join(paths), PYTHONUTF8="1", PYTHONIOENCODING="utf-8",
               PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS=str(p.threads),
               MKL_NUM_THREADS=str(p.threads), OPENBLAS_NUM_THREADS=str(p.threads),
               MPLBACKEND="Agg")
    return env


def valid(path):
    return path.is_dir() or (path.is_file() and path.stat().st_size > 0)


def input_checks(p, needed):
    """Detect wrong checkpoints, altered CUB annotation files and Git LFS pointers early."""
    spec = json.loads((p.config / "assets.json").read_text(encoding="utf-8"))
    tensors = {t["filename"]: t["sha256"] for t in spec["tensors"]}
    expected = {
        p.ckpt: tensors["best_A.pth"],
        p.emb / "RN50_concept_matrix.pt": tensors["RN50_concept_matrix.pt"],
        p.emb / "RN50_classname_embs.pt": tensors["RN50_classname_embs.pt"],
        p.emb / "splits/class_split.pt": tensors["class_split.pt"],
        p.rn50: spec["clip_weight"]["sha256"],
    }
    for key, path in {
        "attributes": p.attributes, "images": p.cub / "images.txt",
        "split": p.cub / "train_test_split.txt", "classes": p.cub / "image_class_labels.txt",
        "parts": p.cub / "parts/part_locs.txt", "labels": p.cub / "attributes/image_attribute_labels.txt",
    }.items():
        expected[path] = spec["annotation_sha256"][key]
    for path in needed:
        if not path.is_file():
            continue
        if path in expected:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != expected[path]:
                yield f"Unexpected SHA-256 for {path}. Verify release, line endings and Git LFS files."
        elif path.suffix == ".pt":
            with path.open("rb") as stream:
                if stream.read(80).startswith(b"version https://git-lfs"):
                    yield f"Git LFS pointer instead of a tensor: {path}"


def preflight(p, steps):
    generated, errors, modules = set(), set(), set()
    for step in steps:
        if not step.script.is_file():
            errors.add(f"Missing entry point: {step.script}")
        modules.update(step.modules)
        for path in step.inputs:
            if path not in generated and not valid(path):
                errors.add(f"Missing input: {path}")
        for path in step.outputs:
            if p.out not in path.resolve().parents or path in generated:
                errors.add(f"Unexpected or duplicate output: {path}")
            if path.exists():
                errors.add(f"Output exists: {path} (choose a fresh --out directory)")
            generated.add(path)
    bundled = p.engines / "E01_E02_E07/third_party/CLIP/clip/__init__.py"
    for mod in modules:
        if (not bundled.is_file() if mod == "clip" else importlib.util.find_spec(mod) is None):
            errors.add(f"Missing Python module: {mod}")
    external = {path for step in steps for path in step.inputs} - generated
    errors.update(input_checks(p, external))
    needs_cuda = any(s.name == "Extract CUB RN50 features" for s in steps)
    if needs_cuda and p.device != "cuda":
        errors.add("Fresh feature extraction needs CUDA. For CPU analysis configure an existing feature cache.")
    uses_device = needs_cuda or any(s.name.startswith(("E00 ", "E04 ", "E05 ", "E06 ", "E08 ")) for s in steps)
    if uses_device and p.device == "cuda" and not errors:
        import torch
        if not torch.cuda.is_available():
            errors.add("CUDA is unavailable in this Python environment.")
    return sorted(errors)


def run(p, steps):
    base = environment(p)
    p.out.mkdir(parents=True, exist_ok=True)
    for step in steps:
        for path in step.inputs:
            if not valid(path):
                raise FileNotFoundError(f"{step.name}: {path}")
        for folder in step.dirs:
            folder.mkdir(parents=True, exist_ok=True)
        print(f"\nRunning {step.name}", flush=True)
        cmd = [sys.executable, str(step.script), *map(str, step.args)]
        env = {**base, **{k: str(v) for k, v in step.env.items()}}
        subprocess.run(cmd, cwd=step.cwd or p.root, env=env, check=True)
        for path in step.outputs:
            if not path.is_file() or not valid(path):
                raise RuntimeError(f"{step.name} did not write {path}")
    print(f"Completed {len(steps)} steps in {p.out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="+", type=str.upper, choices=(*IDS, "ALL"))
    parser.add_argument("--config", type=Path, help="JSON file. Default: config.json if present.")
    parser.add_argument("--out", type=Path, help="Fresh output directory, relative to the current directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Show execution order without inspecting the data")
    mode.add_argument("--check", action="store_true", help="Check input paths and Python packages without running")
    args = parser.parse_args()
    default = Path(__file__).resolve().with_name("config.json")
    cfg = args.config or (default if default.exists() else None)
    try:
        p = Paths(cfg, args.out)
        steps = plan(p, IDS if "ALL" in args.ids else args.ids)
        print("Output:", p.out)
        for num, step in enumerate(steps, 1):
            print(f"{num:2}. {step.name}")
        if args.plan:
            return
        errors = preflight(p, steps)
        if errors:
            raise ValueError("\n" + "\n".join(errors))
        if args.check:
            print("Preflight passed. No experiment was run.")
        else:
            run(p, steps)
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Stopped: {exc}\n")


if __name__ == "__main__":
    main()
