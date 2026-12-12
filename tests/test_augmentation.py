"""第二阶段测试：运动模糊固定参考长度 + 非线性尺度泛化。

运行：
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import copy
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import distance, lighting, motion_blur, runner, shadow  # noqa: E402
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


class LightingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config()
        self.image = np.full((96, 128, 3), 128, dtype=np.uint8)
        self.image[32:64, 32:64, :] = [40, 160, 60]
        self.before = self.image.copy()

    def test_lighting_direction_and_levels(self) -> None:
        for direction in ("bright", "dark"):
            means = []
            for level in runner.BASE_LEVELS:
                params = runner._build_params(
                    self.config, "lighting", level
                )
                params["direction"] = direction
                params["light_direction_seed"] = 12345
                out, applied = lighting.apply(
                    self.image, params, np.random.default_rng(123)
                )
                self.assertEqual(out.shape, self.image.shape)
                self.assertEqual(out.dtype, np.uint8)
                self.assertEqual(applied["light_direction"], direction)

                gray_mean = float(out[:32, :, :].mean())
                means.append(gray_mean)
                block = out[32:64, 32:64, :].astype(np.float32).mean(
                    axis=(0, 1)
                )
                source = self.image[32:64, 32:64, :].astype(
                    np.float32
                ).mean(axis=(0, 1))
                self.assertGreater(block[1], block[0])
                self.assertGreater(block[1], block[2])
                self.assertAlmostEqual(
                    block[0] / block[1], source[0] / source[1], delta=0.03
                )
                self.assertAlmostEqual(
                    block[2] / block[1], source[2] / source[1], delta=0.03
                )

            source_mean = float(self.image[:32, :, :].mean())
            if direction == "bright":
                self.assertGreater(means[0], source_mean)
                self.assertLess(means[0], means[1])
                self.assertLess(means[1], means[2])
            else:
                self.assertLess(means[0], source_mean)
                self.assertGreater(means[0], means[1])
                self.assertGreater(means[1], means[2])
        self.assertTrue(np.array_equal(self.image, self.before))

    def test_lighting_guard_and_replay(self) -> None:
        image = np.zeros((128, 128, 3), dtype=np.uint8)
        image[-8:, :, :] = 255
        ramp = np.linspace(0, 255, 112, dtype=np.uint8)
        image[8:120, :, :] = ramp[:, None, None]
        image[32:64, 32:64, :] = 250
        before = image.copy()

        params = runner._build_params(self.config, "lighting", "strong")
        params["direction"] = "bright"
        params["light_direction_seed"] = 1
        params["max_exposure_increase"] = 0.0
        out, applied = lighting.apply(
            image, params, np.random.default_rng(5)
        )

        self.assertEqual(out.shape, image.shape)
        self.assertEqual(out.dtype, np.uint8)
        self.assertTrue(np.array_equal(image, before))
        self.assertTrue(np.isfinite(out.astype(np.float32)).all())
        self.assertLess(applied["light_mix"], 1.0)
        self.assertLessEqual(
            applied["light_over_out"] - applied["light_over_in"],
            1e-12,
        )
        self.assertLessEqual(
            applied["light_under_out"] - applied["light_under_in"],
            1e-12,
        )
        self.assertTrue(np.array_equal(out[0, :, :], image[0, :, :]))
        self.assertTrue(np.array_equal(out[-1, :, :], image[-1, :, :]))

        payload = json.loads(json.dumps(applied))
        replay = lighting.replay(image, payload)
        self.assertTrue(np.array_equal(out, replay))
        if applied["lighting_guard_identity"]:
            self.assertTrue(np.array_equal(out, image))


class ShadowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config()
        self.image = np.full((96, 128, 3), 128, dtype=np.uint8)
        self.before = self.image.copy()

    def test_shadow_locality_and_levels(self) -> None:
        geometries = []
        strengths = []
        means = []
        for level in runner.BASE_LEVELS:
            params = runner._build_params(self.config, "shadow", level)
            params["shadow_mask_seed"] = 777
            mask, info = shadow._make_mask(
                self.image.shape[:2], params
            )
            self.assertEqual(mask.shape, self.image.shape[:2])
            self.assertEqual(mask.dtype, np.float32)
            self.assertGreaterEqual(float(mask.min()), 0.0)
            self.assertLessEqual(float(mask.max()), 1.0)
            self.assertTrue(np.any((mask > 0.0) & (mask < 1.0)))

            coverage = float(np.mean(mask >= 0.5))
            support = float(np.mean(mask > 0.0))
            coverage_low, coverage_high = self.config["shadow"][
                "coverage_range"
            ]
            self.assertGreaterEqual(coverage, coverage_low)
            self.assertLessEqual(coverage, coverage_high)
            self.assertLessEqual(support, 0.65)

            out, applied = shadow.apply(
                self.image, params, np.random.default_rng(7)
            )
            self.assertEqual(out.shape, self.image.shape)
            self.assertEqual(out.dtype, np.uint8)
            self.assertTrue(np.array_equal(self.image, self.before))
            self.assertTrue(np.array_equal(out[mask == 0], self.image[mask == 0]))
            core = mask >= 0.9
            if np.any(core):
                self.assertLess(
                    float(out[core].mean()),
                    float(self.image[core].mean()),
                )
            geometries.append(applied["geometry"])
            strengths.append(applied["shadow_strength"])
            means.append(float(out.mean()))

        self.assertEqual(geometries[0], geometries[1])
        self.assertEqual(geometries[1], geometries[2])
        self.assertLess(strengths[0], strengths[1])
        self.assertLess(strengths[1], strengths[2])
        self.assertGreater(means[0], means[1])
        self.assertGreater(means[1], means[2])

    def test_shadow_replay_and_seed(self) -> None:
        params = runner._build_params(self.config, "shadow", "medium")
        params["shadow_mask_seed"] = 777
        out1, applied1 = shadow.apply(
            self.image, params, np.random.default_rng(123)
        )
        out2, applied2 = shadow.apply(
            self.image, params, np.random.default_rng(123)
        )
        self.assertTrue(np.array_equal(out1, out2))
        self.assertEqual(applied1, applied2)

        payload = json.loads(json.dumps(applied1))
        replay = shadow.replay(self.image, payload)
        self.assertTrue(np.array_equal(out1, replay))

        params2 = dict(params)
        params2["shadow_mask_seed"] = 778
        _, applied3 = shadow.apply(
            self.image, params2, np.random.default_rng(123)
        )
        self.assertNotEqual(
            applied1["geometry"], applied3["geometry"]
        )

    def test_shadow_tone_guard_and_replay_versions(self) -> None:
        tone_guard = self.config["shadow"]["tone_guard"]
        blocks = np.zeros((96, 96, 3), dtype=np.uint8)
        blocks[0:32, :, :] = 40
        blocks[32:64, :, :] = 128
        blocks[64:96, :, :] = 255
        mask = np.ones((96, 96), dtype=np.float32)
        out = shadow._blend(blocks, mask, 0.35, tone_guard)
        means = [float(out[i : i + 32].mean()) for i in (0, 32, 64)]
        for got, expected in zip(means, (33.0, 83.0, 255.0)):
            self.assertAlmostEqual(got, expected, delta=1.0)

        params = runner._build_params(self.config, "shadow", "medium")
        params["shadow_mask_seed"] = 777
        image = np.full((96, 128, 3), 128, dtype=np.uint8)
        image[32:64, 32:64, :] = [40, 160, 60]
        applied_out, applied = shadow.apply(
            image, params, np.random.default_rng(11)
        )
        mask2, _ = shadow._make_mask(image.shape[:2], params)
        strength = applied["shadow_strength"]

        v2 = json.loads(json.dumps(applied))
        replay2 = shadow.replay(image, v2)
        self.assertTrue(np.array_equal(replay2, applied_out))
        self.assertTrue(
            np.array_equal(
                replay2,
                shadow._blend(image, mask2, strength, tone_guard),
            )
        )
        self.assertTrue(
            np.array_equal(replay2[mask2 == 0], image[mask2 == 0])
        )

        v1 = dict(v2)
        v1["algorithm_version"] = 1
        v1.pop("tone_guard", None)
        replay1 = shadow.replay(image, v1)
        self.assertTrue(
            np.array_equal(
                replay1,
                shadow._blend(image, mask2, strength, None),
            )
        )
        self.assertTrue(
            np.array_equal(replay1[mask2 == 0], image[mask2 == 0])
        )

        missing_guard = dict(v2)
        missing_guard.pop("tone_guard")
        with self.assertRaises(ValueError):
            shadow.replay(image, missing_guard)


class NewModuleValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config()
        self.image = np.full((96, 128, 3), 128, dtype=np.uint8)

    def test_new_module_validation(self) -> None:
        lighting_params = runner._build_params(
            self.config, "lighting", "weak"
        )
        lighting_params["light_direction_seed"] = 1

        with self.assertRaises((TypeError, ValueError)):
            lighting.apply(
                np.zeros((10, 10), dtype=np.uint8),
                lighting_params,
                np.random.default_rng(1),
            )
        with self.assertRaises((TypeError, ValueError)):
            lighting.apply(
                np.zeros((10, 10, 3), dtype=np.float32),
                lighting_params,
                np.random.default_rng(1),
            )

        bad = runner._build_params(self.config, "lighting", "weak")
        bad["light_direction_seed"] = 1
        bad["gain_ratio"] = [1.2, 1.1]
        with self.assertRaises(ValueError):
            lighting.apply(self.image, bad, np.random.default_rng(1))

        bad = runner._build_params(self.config, "lighting", "weak")
        bad["light_direction_seed"] = 1
        bad["direction"] = "sideways"
        with self.assertRaises(ValueError):
            lighting.apply(self.image, bad, np.random.default_rng(1))

        bad_shadow = runner._build_params(self.config, "shadow", "weak")
        bad_shadow["shadow_mask_seed"] = 777
        bad_shadow["strength"] = [1.2, 1.5]
        with self.assertRaises(ValueError):
            shadow.apply(self.image, bad_shadow, np.random.default_rng(1))

        bad_shadow = runner._build_params(self.config, "shadow", "weak")
        bad_shadow["shadow_mask_seed"] = 777
        bad_shadow["coverage_range"] = [0.4, 0.2]
        with self.assertRaises(ValueError):
            shadow.apply(self.image, bad_shadow, np.random.default_rng(1))

        bad_shadow = runner._build_params(self.config, "shadow", "weak")
        bad_shadow["shadow_mask_seed"] = 777
        bad_shadow["coverage_range"] = [0.0, 0.5]
        with self.assertRaises(ValueError):
            shadow.apply(self.image, bad_shadow, np.random.default_rng(1))

        config = copy.deepcopy(self.config)
        config["lighting"]["enabled"] = False
        with self.assertRaises(ValueError):
            runner._resolve_jobs(config, "lighting", "weak")

        config = copy.deepcopy(self.config)
        config.pop("lighting")
        with self.assertRaises(ValueError):
            runner._resolve_jobs(config, "lighting", "weak")
        with self.assertRaises(ValueError):
            runner._resolve_jobs(config, "light_shadow", "all")

        with self.assertRaises(ValueError):
            runner._resolve_jobs(self.config, "lighting", "extreme")
        with self.assertRaises(ValueError):
            runner._resolve_jobs(self.config, "light_shadow", "extreme")
        with self.assertRaises(ValueError):
            runner._resolve_jobs(self.config, "all", "all")
        with self.assertRaises(ValueError):
            runner._resolve_jobs(self.config, "distance", "all")

        self.assertEqual(
            runner._resolve_jobs(self.config, "all", "extreme"),
            [("motion_blur", "extreme")],
        )

        config = copy.deepcopy(self.config)
        config["lighting"]["enabled"] = False
        self.assertEqual(
            runner._resolve_jobs(config, "light_shadow", "all"),
            [
                ("shadow", "weak"),
                ("shadow", "medium"),
                ("shadow", "strong"),
            ],
        )
        config["shadow"]["enabled"] = False
        with self.assertRaises(ValueError):
            runner._resolve_jobs(config, "light_shadow", "all")


class NewModuleRunnerTests(unittest.TestCase):
    def _make_input(self, tmp_path: Path) -> tuple[Path, np.ndarray]:
        image = np.full((96, 128, 3), 128, dtype=np.uint8)
        image[32:64, 32:64, :] = [40, 160, 60]
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        runner._save_png(image, input_dir / "testimg.png")
        return input_dir, image

    def test_light_shadow_runner_batch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            input_dir, _ = self._make_input(tmp_path)
            out = tmp_path / "out"
            args = [
                "--input", str(input_dir),
                "--output", str(out),
                "--module", "light_shadow",
                "--level", "all",
                "--limit", "1",
                "--seed", "99",
                "--config", str(CONFIG_PATH),
            ]
            self.assertEqual(runner.main(args), 0)

            self.assertEqual(
                len(list((out / "originals").glob("*.png"))), 1
            )
            self.assertEqual(len(list((out / "lighting").glob("*.png"))), 3)
            self.assertEqual(len(list((out / "shadow").glob("*.png"))), 3)
            comparisons = list(
                (out / "comparison" / "light_shadow").glob("*.jpg")
            )
            self.assertEqual(len(comparisons), 1)
            with Image.open(comparisons[0]) as im:
                self.assertEqual(im.size, (2048, 1248))

            with (out / "augmentation_records.csv").open(
                "r", newline="", encoding="utf-8-sig"
            ) as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 6)
            meta = json.loads(
                (out / "run_metadata.json").read_text(encoding="utf-8")
            )
            self.assertEqual(meta["modules"], ["lighting", "shadow"])
            self.assertEqual(meta["level"], "all")
            self.assertEqual(meta["image_count"], 1)
            self.assertEqual(meta["outputs_written"], 6)
            self.assertEqual(meta["failures"], 0)

            original = load_image(input_dir / "testimg.png")
            by_key = {}
            for row in rows:
                applied = json.loads(row["params_json"])
                replay = runner.MODULES[row["module"]].replay(
                    original, applied
                )
                got = load_image(Path(row["output_path"]))
                self.assertTrue(
                    np.array_equal(replay, got),
                    f"{row['module']} {row['level']} replay mismatch",
                )
                by_key[(row["module"], row["level"])] = got

            for module in ("lighting", "shadow"):
                single_out = tmp_path / f"single_{module}"
                single_args = [
                    "--input", str(input_dir),
                    "--output", str(single_out),
                    "--module", module,
                    "--level", "medium",
                    "--limit", "1",
                    "--seed", "99",
                    "--config", str(CONFIG_PATH),
                ]
                self.assertEqual(runner.main(single_args), 0)
                single = load_image(
                    single_out
                    / module
                    / f"testimg__{module}__medium.png"
                )
                self.assertTrue(
                    np.array_equal(single, by_key[(module, "medium")]),
                    f"{module} medium differs from batch",
                )

    def test_light_shadow_merge_and_legacy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            input_dir, _ = self._make_input(tmp_path)

            old_config = copy.deepcopy(load_config())
            old_config.pop("lighting")
            old_config.pop("shadow")
            old_config_path = tmp_path / "old.yaml"
            old_config_path.write_text(
                yaml.safe_dump(old_config, sort_keys=False),
                encoding="utf-8",
            )
            old_out = tmp_path / "legacy"
            old_args = [
                "--input", str(input_dir),
                "--output", str(old_out),
                "--module", "all",
                "--level", "medium",
                "--limit", "1",
                "--seed", "99",
                "--config", str(old_config_path),
            ]
            self.assertEqual(runner.main(old_args), 0)
            with (old_out / "augmentation_records.csv").open(
                "r", newline="", encoding="utf-8-sig"
            ) as handle:
                old_rows = list(csv.DictReader(handle))
            self.assertEqual(len(old_rows), 2)
            self.assertEqual(
                {row["module"] for row in old_rows},
                {"distance", "motion_blur"},
            )

            merge_path = tmp_path / "merge.csv"
            old_fields = runner.FIELDNAMES[:49]
            old_row = {key: "" for key in old_fields}
            old_row.update(
                {
                    "original_relpath": "old.png",
                    "module": "distance",
                    "level": "weak",
                    "original_path": "old",
                    "method": "legacy",
                    "params_json": "{}",
                }
            )
            with merge_path.open(
                "w", newline="", encoding="utf-8-sig"
            ) as handle:
                writer = csv.DictWriter(handle, fieldnames=old_fields)
                writer.writeheader()
                writer.writerow(old_row)

            new_row = {key: "" for key in runner.FIELDNAMES}
            new_row.update(
                {
                    "original_relpath": "new.png",
                    "module": "lighting",
                    "level": "weak",
                    "light_direction": "bright",
                    "light_direction_seed": "123",
                    "light_gain": "1.1",
                    "light_gamma": "0.9",
                    "light_contrast": "0.01",
                    "light_mix": "1.0",
                    "params_json": "{}",
                }
            )
            runner._merge_records(merge_path, [new_row])
            runner._merge_records(merge_path, [new_row])

            with merge_path.open(
                "r", newline="", encoding="utf-8-sig"
            ) as handle:
                reader = csv.DictReader(handle)
                merged = list(reader)
                fields = reader.fieldnames
            self.assertEqual(len(fields), 62)
            self.assertEqual(len(merged), 2)
            old = next(row for row in merged if row["module"] == "distance")
            new = next(row for row in merged if row["module"] == "lighting")
            self.assertEqual(old["original_path"], "old")
            self.assertEqual(old["light_direction"], "")
            self.assertEqual(new["light_direction"], "bright")

    def test_light_shadow_source_protection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            input_dir, _ = self._make_input(tmp_path)
            input_path = input_dir / "testimg.png"
            before = input_path.read_bytes()

            # 单模块 --level all 生成单行对比图
            single_out = tmp_path / "single_light"
            single_args = [
                "--input", str(input_dir),
                "--output", str(single_out),
                "--module", "lighting",
                "--level", "all",
                "--limit", "1",
                "--seed", "99",
                "--config", str(CONFIG_PATH),
            ]
            self.assertEqual(runner.main(single_args), 0)
            comparisons = list(
                (single_out / "comparison" / "lighting").glob("*.jpg")
            )
            self.assertEqual(len(comparisons), 1)
            with Image.open(comparisons[0]) as im:
                self.assertEqual(im.size, (2048, 416))

            # 输出目录位于输入目录内时，不应被二次读取
            inside_out = input_dir / "out"
            inside_args = [
                "--input", str(input_dir),
                "--output", str(inside_out),
                "--module", "light_shadow",
                "--level", "all",
                "--limit", "1",
                "--seed", "99",
                "--config", str(CONFIG_PATH),
            ]
            self.assertEqual(runner.main(inside_args), 0)
            self.assertEqual(input_path.read_bytes(), before)
            with (inside_out / "augmentation_records.csv").open(
                "r", newline="", encoding="utf-8-sig"
            ) as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 6)

            # 输出根等于输入目录：拒绝
            bad_args = [
                "--input", str(input_dir),
                "--output", str(input_dir),
                "--module", "lighting",
                "--level", "weak",
                "--limit", "1",
                "--seed", "99",
                "--config", str(CONFIG_PATH),
            ]
            self.assertNotEqual(runner.main(bad_args), 0)
            self.assertEqual(input_path.read_bytes(), before)

            with self.assertRaises(RuntimeError):
                runner._assert_safe_output(
                    input_path, {input_path.resolve()}
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
