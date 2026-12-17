"""Offline integration checks for the root launcher, using no research data."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from pipeline.core import IDS, ROOT, Paths, Step
from run import environment, plan, preflight, run


class LauncherTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name) / "CUB input 공백"
        self.work.mkdir()
        self.config = self.work / "settings.json"

    def paths(self, **changes):
        self.config.write_text(json.dumps(changes), encoding="utf-8")
        return Paths(self.config)

    def test_all_routes_and_artifacts(self):
        p = self.paths()
        steps = plan(p, IDS)
        self.assertEqual([s.name for s in steps], [s.name for s in plan(p, reversed(IDS))])
        previous = set()
        for step in steps:
            self.assertTrue(step.script.is_file(), step.script)
            for path in step.inputs:
                if p.out in path.parents:
                    self.assertIn(path, previous, step.name)
                elif ROOT in path.parents:
                    self.assertTrue(path.exists(), path)
            for output in step.outputs:
                self.assertIn(p.out, output.parents)
                self.assertNotIn(output, previous)
                previous.add(output)
        for name in IDS:
            self.assertTrue(any(p.out / name in path.parents for path in previous), name)
        self.assertEqual(sum("Fit probes" in s.name for s in steps), 1)
        self.assertEqual(sum("Extract CUB" in s.name for s in steps), 1)

    def test_automatic_dependencies(self):
        p = self.paths()
        for name in ("E01", "E02", "E03", "E05", "E07"):
            steps = plan(p, [name])
            self.assertIn(p.evaluation / "image_results.npz", {out for s in steps for out in s.outputs})
        self.assertTrue(plan(p, ["E08"])[0].name.startswith("E00"))
        for name in ("E04", "E06"):
            self.assertTrue(all(s.name.startswith(name) for s in plan(p, [name])))

    def test_cached_e03_needs_no_images_and_writes_nowhere_on_check(self):
        p = self.paths(device="cpu", features="cache/features.npz", evaluation="eval")
        self.assertEqual(p.features, self.work / "cache/features.npz")
        steps = plan(p, ["E03"])
        needed = {x for s in steps for x in s.inputs}
        self.assertNotIn(p.rn50, needed)
        self.assertNotIn(p.cub / "images", needed)
        self.assertIn(p.features, needed)
        errors = "\n".join(preflight(p, steps))
        self.assertIn(str(p.cub / "image_class_labels.txt"), errors)
        self.assertNotIn(str(p.flat), errors)
        self.assertFalse(p.out.exists())
        with self.assertRaises(ValueError):
            plan(p, ["E01", "E03"])

    def test_invalid_settings(self):
        for cfg in ({"typo": 1}, {"evaluation": "cache"}, {"device": "tpu"}, {"threads": False},
                    {"workers": -1}, {"features": "pilot_features.npz"}):
            with self.assertRaises(ValueError):
                self.paths(**cfg)

    def test_runtime_environment(self):
        p = self.paths(threads=3)
        with patch.dict(os.environ, {"EZPC_FIXTURE": "1", "E01_FEATURES": "wrong"}):
            env = environment(p)
        self.assertNotIn("EZPC_FIXTURE", env)
        self.assertNotIn("E01_FEATURES", env)
        self.assertEqual(env["MKL_NUM_THREADS"], "3")

    def test_stage_in_path_with_space_and_refuse_replacement(self):
        p = self.paths(device="cpu")
        table = p.out / "E01/table.csv"
        step = Step("copy", ROOT / "pipeline/prepare.py", (self.config, table),
                    inputs=(self.config,), outputs=(table,))
        self.assertEqual(preflight(p, [step]), [])
        run(p, [step])
        self.assertEqual(table.read_bytes(), self.config.read_bytes())
        self.assertIn("Output exists", preflight(p, [step])[0])
        with self.assertRaises(RuntimeError):
            run(p, [Step("missing", ROOT / "pipeline/prepare.py", (self.config, table.with_suffix(".txt")),
                         outputs=(table.with_suffix(".json"),))])

    def test_science_config_checksums(self):
        p = self.paths()
        spec = json.loads((p.config / "assets.json").read_text(encoding="utf-8"))
        for name, expected in spec["configuration_sha256"].items():
            self.assertEqual(hashlib.sha256((p.config / name).read_bytes()).hexdigest(), expected, name)
        clip = p.config.parent / "third_party/CLIP/clip"
        for name, expected in spec["clip_module_sha256"].items():
            data = (clip / name).read_bytes().replace(b"\r\n", b"\n")
            self.assertEqual(hashlib.sha256(data).hexdigest(), expected, name)

    def test_all_plan_from_another_directory(self):
        result = subprocess.run([sys.executable, str(ROOT / "run.py"), "all", "--plan",
                                 "--out", str(self.work / "preview")], cwd=self.work,
                                text=True, capture_output=True, encoding="utf-8", env=dict(os.environ, PYTHONUTF8="1"))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse((self.work / "preview").exists())
        for name in IDS:
            self.assertIn(name, result.stdout)


if __name__ == "__main__":
    unittest.main()
