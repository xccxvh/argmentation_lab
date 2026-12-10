"""第二阶段测试：运动模糊固定参考长度 + 非线性尺度泛化。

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

import cv2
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
    base[height // 3 : 2 * height // 3, width // 3 : 2 * width // 3] = [30, 160, 60]
    return base


def make_large_image(height: int, width: int) -> np.ndarray:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[height // 4 : 3 * height // 4, width // 4 : 3 * width // 4] = [40, 160, 60]
    image[
        height // 2 : min(height, height // 2 + 40),
        width // 3 : 2 * width // 3,
    ] = [220, 220, 220]
    return image


def load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def baseline_distance_params(config: dict, level: str) -> dict:
    params = runner._build_params(config, "distance", level)
    params["method"] = "scale_pad"
    return params


class DistanceBaselineTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.image = make_image()

    def test_all_levels_padding_area(self):
        for level in runner.BASE_LEVELS:
            with self.subTest(level=level):
                params = baseline_distance_params(self.config, level)
                out, applied = distance.apply(
                    self.image, params, np.random.default_rng(1234)
                )

                self.assertEqual(out.shape, self.image.shape)
                self.assertEqual(out.dtype, np.uint8)
                self.assertEqual(applied["padding_mode"], "blurred_reflect")
                self.assertGreater(applied["padding_blur_sigma"], 0)
                self.assertGreater(applied["feather_sigma"], 0)

                content = applied["content_area_ratio"]
                padding = applied["padding_area_ratio"]
                expected_content = (
                    applied["scale_factor"] * applied["scale_factor_y"]
                )
                self.assertAlmostEqual(content, expected_content, places=5)
                self.assertAlmostEqual(padding, 1.0 - content, places=5)

                low, high = params["scale_range"]
                pad_min = 1.0 - high * high
                pad_max = 1.0 - low * low
                self.assertGreaterEqual(padding, pad_min - 1e-2)
                self.assertLessEqual(padding, pad_max + 1e-2)

    def test_blurred_reflect_content_sharp_padding_blurred(self):
        params = baseline_distance_params(self.config, "medium")
        out_blur, applied = distance.apply(
            self.image, params, np.random.default_rng(77)
        )

        params_reflect = dict(params)
        params_reflect["padding_mode"] = "reflect"
        out_ref, _ = distance.apply(
            self.image, params_reflect, np.random.default_rng(77)
        )

        self.assertFalse(np.array_equal(out_blur, out_ref))

        top, left = applied["paste_position"]
        content_w, content_h = applied["content_size"]
        cy0 = top + content_h // 4
        cy1 = top + 3 * content_h // 4
        cx0 = left + content_w // 4
        cx1 = left + 3 * content_w // 4
        self.assertTrue(
            np.array_equal(
                out_blur[cy0:cy1, cx0:cx1], out_ref[cy0:cy1, cx0:cx1]
            )
        )

        h, w = self.image.shape[:2]
        mask = np.ones((h, w), dtype=bool)
        mask[top : top + content_h, left : left + content_w] = False
        gray_blur = cv2.cvtColor(out_blur, cv2.COLOR_RGB2GRAY)
        gray_ref = cv2.cvtColor(out_ref, cv2.COLOR_RGB2GRAY)
        lap_blur = cv2.Laplacian(gray_blur, cv2.CV_64F)[mask].var()
        lap_ref = cv2.Laplacian(gray_ref, cv2.CV_64F)[mask].var()
        self.assertLess(lap_blur, lap_ref)

    def test_fixed_seed_reproducible(self):
        params = baseline_distance_params(self.config, "strong")
        out1, applied1 = distance.apply(
            self.image, params, np.random.default_rng(2026)
        )
        out2, applied2 = distance.apply(
            self.image, params, np.random.default_rng(2026)
        )
        self.assertTrue(np.array_equal(out1, out2))
        self.assertEqual(applied1, applied2)

    def test_input_not_modified(self):
        params = baseline_distance_params(self.config, "medium")
        before = self.image.copy()
        distance.apply(self.image, params, np.random.default_rng(7))
        self.assertTrue(np.array_equal(before, self.image))

    def test_legacy_padding_modes(self):
        for mode in ("reflect", "replicate"):
            with self.subTest(mode=mode):
                params = baseline_distance_params(self.config, "strong")
                params["padding_mode"] = mode
                out, applied = distance.apply(
                    self.image, params, np.random.default_rng(11)
                )
                self.assertEqual(out.shape, self.image.shape)
                self.assertEqual(applied["padding_mode"], mode)
                self.assertEqual(applied["padding_blur_sigma"], 0.0)
                self.assertEqual(applied["feather_sigma"], 0.0)

    def test_padding_area_warning(self):
        params = baseline_distance_params(self.config, "medium")
        params["scale_range"] = [0.5, 0.5]
        _, applied = distance.apply(
            self.image, params, np.random.default_rng(5)
        )
        self.assertGreater(applied["padding_area_ratio"], 0.20)

        status, issues = runner._apply_extra_quality_checks(
            "ok", "", applied, {"max_padding_area_ratio": 0.20}
        )
        self.assertEqual(status, "warning")
        self.assertIn("padding_area", issues)


class DistanceNonlinearTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.image = make_image()

    def test_nonlinear_scale_levels(self):
        expected_scales = {"weak": 0.85, "medium": 0.70, "strong": 0.55}
        for level in runner.BASE_LEVELS:
            with self.subTest(level=level):
                params = runner._build_params(self.config, "distance", level)
                self.assertEqual(params["method"], "nonlinear_scale")
                out, applied = distance.apply(
                    self.image, params, np.random.default_rng(123)
                )

                self.assertEqual(out.shape, self.image.shape)
                self.assertEqual(out.dtype, np.uint8)
                self.assertEqual(applied["method"], "nonlinear_scale")
                self.assertAlmostEqual(
                    applied["center_scale"], expected_scales[level], places=6
                )
                self.assertEqual(applied["transition_ratio"], 0.7)
                self.assertTrue(applied["mapping_monotonic"])
                self.assertEqual(applied["out_of_bounds_pixels"], 0)
                self.assertLess(applied["boundary_max_error_px"], 1e-3)
                self.assertFalse(np.array_equal(out, self.image))

                # 边界必须保持不动，且没有用填充覆盖
                self.assertTrue(np.array_equal(out[0, :, :], self.image[0, :, :]))
                self.assertTrue(
                    np.array_equal(out[-1, :, :], self.image[-1, :, :])
                )
                self.assertTrue(np.array_equal(out[:, 0, :], self.image[:, 0, :]))
                self.assertTrue(
                    np.array_equal(out[:, -1, :], self.image[:, -1, :])
                )

    def test_radial_mapping_monotonic(self):
        t = np.linspace(0.0, 1.0, 1001)
        for scale in (0.85, 0.70, 0.55):
            with self.subTest(scale=scale):
                mapped = distance._radial_mapping(t, scale, 0.7)
                self.assertAlmostEqual(float(mapped[0]), 0.0, places=9)
                self.assertAlmostEqual(float(mapped[-1]), 1.0, places=9)
                self.assertTrue(np.all(np.diff(mapped) > 0.0))

    def test_nonlinear_scale_reproducible(self):
        params = runner._build_params(self.config, "distance", "strong")
        out1, applied1 = distance.apply(
            self.image, params, np.random.default_rng(1)
        )
        out2, applied2 = distance.apply(
            self.image, params, np.random.default_rng(1)
        )
        self.assertTrue(np.array_equal(out1, out2))
        self.assertEqual(applied1, applied2)

    def test_input_not_modified(self):
        params = runner._build_params(self.config, "distance", "medium")
        before = self.image.copy()
        distance.apply(self.image, params, np.random.default_rng(2))
        self.assertTrue(np.array_equal(before, self.image))

    def test_center_and_transition_configurable(self):
        params = runner._build_params(self.config, "distance", "medium")
        params["nonlinear"] = dict(params["nonlinear"])
        params["nonlinear"]["center"] = [0.4, 0.6]
        params["nonlinear"]["transition_ratio"] = 0.5
        out, applied = distance.apply(
            self.image, params, np.random.default_rng(3)
        )
        self.assertEqual(applied["center"], [0.4, 0.6])
        self.assertEqual(applied["transition_ratio"], 0.5)
        self.assertTrue(applied["mapping_monotonic"])
        self.assertEqual(out.shape, self.image.shape)


class MotionBlurTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.image = make_image(seed=3)

    def _check_applied(self, applied: dict, params: dict):
        h, w = self.image.shape[:2]
        long_side = max(h, w)
        ref_spec = params["kernel_length_ref"]
        if isinstance(ref_spec, (list, tuple)):
            ref_low, ref_high = float(ref_spec[0]), float(ref_spec[1])
        else:
            ref_low = ref_high = float(ref_spec)
        self.assertGreaterEqual(applied["kernel_length_ref"], ref_low)
        self.assertLessEqual(applied["kernel_length_ref"], ref_high)
        self.assertEqual(applied["reference_long_side"], 640)
        self.assertEqual(applied["source_long_side"], long_side)
        expected_source = max(
            3, int(round(applied["source_kernel_length_float"]))
        )
        self.assertEqual(applied["kernel_length"], expected_source)
        expected_effective = (
            applied["kernel_length"]
            * applied["reference_long_side"]
            / long_side
        )
        self.assertAlmostEqual(
            applied["kernel_length_ref_effective"], expected_effective, places=3
        )
        self.assertAlmostEqual(applied["kernel_sum"], 1.0, places=5)
        self.assertLessEqual(applied["kernel_centroid_to_anchor_px"], 0.75)

    def test_all_levels_and_modes(self):
        for level in runner.MOTION_LEVELS:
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
                    self.assertIn("kernel_length_ref", applied)
                    self.assertIn("kernel_size", applied)
                    self._check_applied(applied, params)

    def test_input_not_modified(self):
        params = runner._build_params(self.config, "motion_blur", "strong")
        before = self.image.copy()
        motion_blur.apply(self.image, params, np.random.default_rng(5))
        self.assertTrue(np.array_equal(before, self.image))

    def test_levels_fixed_and_increasing(self):
        expected = {"weak": 3.0, "medium": 6.0, "strong": 10.0, "extreme": 15.0}
        refs = []
        for level in runner.MOTION_LEVELS:
            params = runner._build_params(self.config, "motion_blur", level)
            self.assertEqual(float(params["kernel_length_ref"]), expected[level])
            _, applied = motion_blur.apply(
                self.image, params, np.random.default_rng(42)
            )
            refs.append(applied["kernel_length_ref"])
            self.assertEqual(applied["kernel_length_ref"], expected[level])
        self.assertEqual(refs, [3.0, 6.0, 10.0, 15.0])

    def test_same_image_same_direction(self):
        direction_seed = runner.stable_subseed(
            99, "test.png", "motion_blur", "direction"
        )
        angles = []
        for level in runner.MOTION_LEVELS:
            params = runner._build_params(self.config, "motion_blur", level)
            params["direction_seed"] = direction_seed
            _, applied = motion_blur.apply(
                self.image, params, np.random.default_rng(123)
            )
            angles.append(applied["angle"])
        self.assertEqual(len(set(angles)), 1)

        other_seed = runner.stable_subseed(
            99, "other.png", "motion_blur", "direction"
        )
        params = runner._build_params(self.config, "motion_blur", "weak")
        params["direction_seed"] = other_seed
        _, other = motion_blur.apply(
            self.image, params, np.random.default_rng(123)
        )
        self.assertNotEqual(other["angle"], angles[0])

    def test_kernel_normalized_and_centered(self):
        for level in runner.MOTION_LEVELS:
            with self.subTest(level=level):
                params = runner._build_params(
                    self.config, "motion_blur", level
                )
                _, applied = motion_blur.apply(
                    self.image, params, np.random.default_rng(7)
                )
                self.assertAlmostEqual(applied["kernel_sum"], 1.0, places=5)
                self.assertLess(applied["kernel_center_offset_px"], 1.0)
                self.assertLessEqual(
                    applied["kernel_centroid_to_anchor_px"], 0.75
                )

    def test_reference_resolution_consistency(self):
        image_3072 = make_large_image(2048, 3072)
        image_4000 = make_large_image(3000, 4000)
        params = runner._build_params(self.config, "motion_blur", "medium")

        _, a = motion_blur.apply(
            image_3072, params, np.random.default_rng(123)
        )
        _, b = motion_blur.apply(
            image_4000, params, np.random.default_rng(123)
        )

        self.assertEqual(a["kernel_length_ref"], 6.0)
        self.assertEqual(b["kernel_length_ref"], 6.0)
        self.assertNotEqual(a["kernel_length"], b["kernel_length"])
        self.assertAlmostEqual(
            a["kernel_length_ref_effective"], 6.0, delta=0.15
        )
        self.assertAlmostEqual(
            b["kernel_length_ref_effective"], 6.0, delta=0.15
        )
        self.assertAlmostEqual(
            a["kernel_length_ref_effective"],
            b["kernel_length_ref_effective"],
            delta=0.20,
        )


class SeedTests(unittest.TestCase):
    def test_stable_subseed(self):
        a = runner.stable_subseed(1, "a/b.png", "distance", "weak")
        self.assertEqual(a, runner.stable_subseed(1, "a/b.png", "distance", "weak"))
        self.assertNotEqual(a, runner.stable_subseed(2, "a/b.png", "distance", "weak"))
        self.assertNotEqual(a, runner.stable_subseed(1, "a/c.png", "distance", "weak"))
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
    def _write_input(self, tmp_path: Path) -> tuple[Path, np.ndarray]:
        image = make_image(seed=21)
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        input_path = input_dir / "testimg.png"
        runner._save_png(image, input_path)
        return input_dir, image

    def test_end_to_end_and_reproducible(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            input_dir, image = self._write_input(tmp_path)
            out_a = tmp_path / "out_a"
            out_b = tmp_path / "out_b"

            base_args = [
                "--input", str(input_dir),
                "--output", str(out_a),
                "--module", "all",
                "--level", "medium",
                "--limit", "1",
                "--seed", "99",
                "--config", str(CONFIG_PATH),
            ]
            self.assertEqual(runner.main(base_args), 0)

            args_b = list(base_args)
            args_b[args_b.index(str(out_a))] = str(out_b)
            self.assertEqual(runner.main(args_b), 0)

            self.assertTrue(
                (out_a / "originals" / "testimg__original.png").exists()
            )
            distance_png = out_a / "distance" / "testimg__distance__medium.png"
            blur_png = out_a / "motion_blur" / "testimg__motion_blur__medium.png"
            self.assertTrue(distance_png.exists())
            self.assertTrue(blur_png.exists())

            distance_a = load_image(distance_png)
            distance_b = load_image(
                out_b / "distance" / "testimg__distance__medium.png"
            )
            blur_a = load_image(blur_png)
            blur_b = load_image(
                out_b / "motion_blur" / "testimg__motion_blur__medium.png"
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
            self.assertEqual(
                {row["module"] for row in rows}, {"distance", "motion_blur"}
            )
            for row in rows:
                self.assertEqual(row["quality_status"], "ok")
                params = json.loads(row["params_json"])
                self.assertIn("seed", params)
                self.assertIn("config_file", params)

            distance_row = next(
                row for row in rows if row["module"] == "distance"
            )
            blur_row = next(
                row for row in rows if row["module"] == "motion_blur"
            )
            self.assertEqual(distance_row["method"], "nonlinear_scale")
            self.assertNotEqual(distance_row["center_scale"], "")
            self.assertEqual(distance_row["padding_area_ratio"], "0.0")
            self.assertEqual(distance_row["mapping_monotonic"], "True")
            self.assertNotEqual(blur_row["kernel_length_ref"], "")
            self.assertNotEqual(blur_row["direction_seed"], "")
            self.assertNotEqual(blur_row["laplacian_variance_ratio"], "")
            self.assertGreater(
                float(blur_row["laplacian_variance_ratio"]), 0.0
            )

            self.assertTrue(
                np.array_equal(load_image(input_dir / "testimg.png"), image)
            )
            self.assertTrue((out_a / "run_metadata.json").exists())

    def test_extreme_level_runs_motion_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            input_dir, _ = self._write_input(tmp_path)
            out = tmp_path / "out_extreme"
            args = [
                "--input", str(input_dir),
                "--output", str(out),
                "--module", "all",
                "--level", "extreme",
                "--limit", "1",
                "--seed", "99",
                "--config", str(CONFIG_PATH),
            ]
            self.assertEqual(runner.main(args), 0)

            self.assertTrue(
                (out / "motion_blur" / "testimg__motion_blur__extreme.png").exists()
            )
            self.assertFalse(
                (out / "distance" / "testimg__distance__extreme.png").exists()
            )
            with (out / "augmentation_records.csv").open(
                "r", newline="", encoding="utf-8-sig"
            ) as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["module"], "motion_blur")
            self.assertEqual(rows[0]["level"], "extreme")
            self.assertEqual(float(rows[0]["kernel_length_ref"]), 15.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
