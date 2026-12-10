"""第一阶段两个模块的基础测试。

运行：
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import distance, motion_blur, runner  # noqa: E402
from src.image_loader import load_image  # noqa: E402

CONFIG_PATH = ROOT / "config" / "augmentation.yaml"


def make_image(height: int = 120, width: int = 160, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.integers(40, 220, size=(height, width, 3), dtype=np.uint8)
    # 加一点低频结构，避免纯噪声图
    base[height // 3 : 2 * height // 3, width // 3 : 2 * width // 3] = [30, 160, 60]
    return base


def load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


class DistanceTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.image = make_image()

    def test_all_levels(self):
        for level in runner.LEVELS:
            with self.subTest(level=level):
                params = runner._build_params(self.config, "distance", level)
                rng = np.random.default_rng(1234)
                out, applied = distance.apply(self.image, params, rng)

                self.assertEqual(out.shape, self.image.shape)
                self.assertEqual(out.dtype, np.uint8)
                self.assertTrue(np.array_equal(out, distance.apply(
                    self.image, params, np.random.default_rng(1234)
                )[0]))
                for key in ("scale_factor", "offset_x", "offset_y", "padding_mode"):
                    self.assertIn(key, applied)

                low, high = params["scale_range"]
                self.assertGreaterEqual(applied["scale_factor"], low - 0.001)
                self.assertLessEqual(applied["scale_factor"], high + 0.001)
                self.assertEqual(applied["padding_mode"], params["padding_mode"])

    def test_input_not_modified(self):
        params = runner._build_params(self.config, "distance", "medium")
        before = self.image.copy()
        distance.apply(self.image, params, np.random.default_rng(7))
        self.assertTrue(np.array_equal(before, self.image))

    def test_replicate_padding(self):
        params = runner._build_params(self.config, "distance", "strong")
        params["padding_mode"] = "replicate"
        out, applied = distance.apply(
            self.image, params, np.random.default_rng(11)
        )
        self.assertEqual(applied["padding_mode"], "replicate")
        self.assertEqual(out.shape, self.image.shape)


class MotionBlurTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.image = make_image(seed=3)

    def test_all_levels_and_modes(self):
        for level in runner.LEVELS:
            for mode in ("linear", "shake_like"):
                with self.subTest(level=level, mode=mode):
                    params = runner._build_params(
                        self.config, "motion_blur", level
                    )
                    params["mode"] = [mode]
                    seed = 2026
                    out, applied = motion_blur.apply(
                        self.image, params, np.random.default_rng(seed)
                    )
                    out2, applied2 = motion_blur.apply(
                        self.image, params, np.random.default_rng(seed)
                    )

                    self.assertEqual(out.shape, self.image.shape)
                    self.assertEqual(out.dtype, np.uint8)
                    self.assertTrue(np.array_equal(out, out2))
                    self.assertEqual(applied, applied2)
                    self.assertEqual(applied["mode"], mode)
                    self.assertIn("kernel_length", applied)
                    self.assertIn("angle", applied)
                    self.assertIn("kernel_size", applied)
                    self.assertAlmostEqual(applied["kernel_sum"], 1.0, places=5)

    def test_input_not_modified(self):
        params = runner._build_params(self.config, "motion_blur", "strong")
        before = self.image.copy()
        motion_blur.apply(self.image, params, np.random.default_rng(5))
        self.assertTrue(np.array_equal(before, self.image))

    def test_kernel_length_range(self):
        params = runner._build_params(self.config, "motion_blur", "weak")
        for seed in range(10):
            _, applied = motion_blur.apply(
                self.image, params, np.random.default_rng(seed)
            )
            low, high = params["kernel_length"]
            self.assertGreaterEqual(applied["kernel_length"], low)
            self.assertLessEqual(applied["kernel_length"], high)


class SeedTests(unittest.TestCase):
    def test_stable_subseed(self):
        a = runner.stable_subseed(1, "a/b.png", "distance", "weak")
        b = runner.stable_subseed(1, "a/b.png", "distance", "weak")
        self.assertEqual(a, b)
        self.assertNotEqual(
            a, runner.stable_subseed(2, "a/b.png", "distance", "weak")
        )
        self.assertNotEqual(
            a, runner.stable_subseed(1, "a/c.png", "distance", "weak")
        )
        self.assertNotEqual(
            a, runner.stable_subseed(1, "a/b.png", "motion_blur", "weak")
        )
        self.assertNotEqual(
            a, runner.stable_subseed(1, "a/b.png", "distance", "strong")
        )


class LoaderAndQualityTests(unittest.TestCase):
    def test_load_png_rgb(self):
        image = make_image(seed=9)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.png"
            runner._save_png(image, path)
            loaded = load_image(path)
        self.assertEqual(loaded.shape, image.shape)
        self.assertTrue(np.array_equal(loaded, image))

    def test_quality_flags_size_change(self):
        original = make_image()
        output = np.zeros((60, 80, 3), dtype=np.uint8)
        status, issues, stats = runner._check_output(original, output, {})
        self.assertEqual(status, "warning")
        self.assertIn("size_changed", issues)
        self.assertIn("mean_luma", stats)


class RunnerTests(unittest.TestCase):
    def test_end_to_end_and_reproducible(self):
        image = make_image(seed=21)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            input_dir = tmp_path / "input"
            input_dir.mkdir()
            input_path = input_dir / "testimg.png"
            runner._save_png(image, input_path)
            out_a = tmp_path / "out_a"
            out_b = tmp_path / "out_b"

            base_args = [
                "--input", str(input_dir),
                "--output", str(out_a),
                "--module", "all",
                "--level", "weak",
                "--limit", "1",
                "--seed", "99",
                "--config", str(CONFIG_PATH),
            ]
            self.assertEqual(runner.main(base_args), 0)

            args_b = list(base_args)
            args_b[args_b.index(str(out_a))] = str(out_b)
            self.assertEqual(runner.main(args_b), 0)

            self.assertTrue((out_a / "originals" / "testimg__original.png").exists())
            distance_png = out_a / "distance" / "testimg__distance__weak.png"
            blur_png = out_a / "motion_blur" / "testimg__motion_blur__weak.png"
            self.assertTrue(distance_png.exists())
            self.assertTrue(blur_png.exists())

            distance_a = load_image(distance_png)
            distance_b = load_image(
                out_b / "distance" / "testimg__distance__weak.png"
            )
            blur_a = load_image(blur_png)
            blur_b = load_image(
                out_b / "motion_blur" / "testimg__motion_blur__weak.png"
            )
            self.assertTrue(np.array_equal(distance_a, distance_b))
            self.assertTrue(np.array_equal(blur_a, blur_b))
            self.assertEqual(distance_a.shape, image.shape)
            self.assertEqual(blur_a.shape, image.shape)

            with (out_a / "augmentation_records.csv").open(
                "r", newline="", encoding="utf-8-sig"
            ) as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            modules = {row["module"] for row in rows}
            self.assertEqual(modules, {"distance", "motion_blur"})
            for row in rows:
                self.assertEqual(row["quality_status"], "ok")
                params = json.loads(row["params_json"])
                self.assertIn("seed", params)
                self.assertIn("config_file", params)

            # 原始输入图片没有被修改
            self.assertTrue(np.array_equal(load_image(input_path), image))
            self.assertTrue((out_a / "run_metadata.json").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
