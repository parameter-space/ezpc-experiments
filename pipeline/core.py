"""Shared paths and subprocess descriptions. No ML packages are needed to plan a run."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IDS = tuple(f"E{i:02d}" for i in range(9))
CHECKPOINT = "CUB-200-2011_backbone_RN50_weight_5.0_epoch_10000_lr_0.01_bs_1000000"


@dataclass
class Step:
    name: str
    script: Path
    args: tuple = ()
    cwd: Path | None = None
    env: dict = field(default_factory=dict)
    inputs: tuple = ()
    outputs: tuple = ()
    dirs: tuple = ()
    modules: tuple = ()


class Paths:
    """Resolve all user paths once, relative to the supplied JSON file."""

    def __init__(self, config=None, out=None):
        self.root = ROOT
        self.engines = ROOT / "engines"
        self.config = self.engines / "E01_E02_E07/config"
        folder = config.resolve().parent if config else ROOT
        data = json.loads(config.read_text(encoding="utf-8-sig")) if config else {}
        if not isinstance(data, dict):
            raise ValueError("Settings must be a JSON object.")

        def path(key, default):
            value = data.pop(key, None)
            if value is None:
                return default
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Expected a path for {key}")
            return (folder / Path(value).expanduser()).resolve()

        base = path("data", folder / "data")
        self.cub = path("cub", base / "CUB_200_2011")
        choices = [self.cub / "attributes/attributes.txt", self.cub / "attributes.txt",
                   self.cub.parent / "attributes.txt"]
        self.attributes = next((f for f in choices if f.is_file()), choices[0])
        self.assets = path("assets", base / "ezpc")
        self.emb = self.assets / "CUB-200-2011/embeddings"
        self.ckpt = path("ckpt", self.assets / "checkpoints" / CHECKPOINT / "best_A.pth")
        self.rn50 = path("rn50", base / "clip/RN50.pt")
        self.out = path("out", folder / "results")
        if out:
            self.out = out.resolve()
        self.shared = self.out / "_shared"
        self.flat = self.shared / "assets"
        self.cached_features = path("features", None)
        self.cached_evaluation = path("evaluation", None)
        if self.cached_evaluation and not self.cached_features:
            raise ValueError("Specify matching features with an external evaluation.")
        self.features = self.cached_features or self.shared / "features/features.npz"
        if self.features.name != "features.npz":
            raise ValueError("features must point to a full features.npz file")
        self.evaluation = self.cached_evaluation or self.shared / "evaluate"
        self.device = data.pop("device", "cuda")
        if self.device not in ("cuda", "cpu"):
            raise ValueError("device must be cuda or cpu")
        self.workers = data.pop("workers", 0)
        self.threads = data.pop("threads", 2)
        if type(self.workers) != int or self.workers < 0 or type(self.threads) != int or self.threads < 1:
            raise ValueError("workers must be a non-negative integer and threads a positive integer")
        if data:
            raise ValueError("Unknown settings: " + ", ".join(sorted(data)))
