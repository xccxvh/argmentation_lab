"""全局光照强度泛化（Global Tone / Lighting）。

只做二维 RGB 光度模拟：
- 整幅图同向变亮或变暗；
- 三个通道共用同一比例表，保持绿色果粒/叶片的通道比例；
- 用 max(R,G,B) 作为亮度索引，亮部平滑过渡；
- 通过过曝/欠曝增量保护选择 light_mix，必要时退回原图并记录警告。

不估计真实曝光、太阳角度或照度；不改变坐标、不引入新依赖。
"""

from __future__ import annotations

import cv2
import numpy as np

ALGORITHM_VERSION = 1
_MIX_CANDIDATES = (1.0, 0.75, 0.50, 0.25)


def _validate_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray):
        raise TypeError("lighting 输入必须是 numpy.ndarray")
    if (
        image.ndim != 3
        or image.shape[0] <= 0
        or image.shape[1] <= 0
        or image.shape[2] != 3
    ):
        raise ValueError(f"lighting 需要非空 HxWx3 RGB 图像，实际 shape={image.shape}")
    if image.dtype != np.uint8:
        raise ValueError(f"lighting 需要 uint8 图像，实际 dtype={image.dtype}")


def _finite(value, name: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是数值，实际为: {value!r}") from exc
    if not np.isfinite(out):
        raise ValueError(f"{name} 必须是有限值，实际为: {value!r}")
    return out


def _sample_range(rng: np.random.Generator, value, name: str) -> float:
    """标量直接返回；二元范围按均匀分布采样。"""
    if isinstance(value, (int, float, np.integer, np.floating)):
        return _finite(value, name)
    if isinstance(value, (list, tuple, np.ndarray)) and len(value) == 2:
        low = _finite(value[0], name)
        high = _finite(value[1], name)
        if low > high:
            raise ValueError(f"{name} 范围下界不能大于上界: {value!r}")
        return float(rng.uniform(low, high))
    raise ValueError(f"{name} 必须是标量或 [low, high]，实际为: {value!r}")


def _sample_tone(params: dict, rng: np.random.Generator) -> dict:
    """采样方向、gain、gamma、contrast，返回实际色调参数。"""
    if not isinstance(rng, np.random.Generator):
        raise TypeError("lighting 需要 numpy.random.Generator")

    direction = str(params.get("direction", "random")).lower()
    if direction not in ("random", "bright", "dark"):
        raise ValueError(
            f"direction 必须是 random/bright/dark，实际为: {direction!r}"
        )

    direction_seed = params.get("light_direction_seed")
    if direction_seed is not None:
        try:
            direction_seed = int(direction_seed)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"light_direction_seed 必须是整数，实际为: {direction_seed!r}"
            ) from exc
        if direction_seed < 0:
            raise ValueError(
                f"light_direction_seed 不能为负: {direction_seed}"
            )

    probability = _finite(
        params.get("brighten_probability", 0.50), "brighten_probability"
    )
    if not 0.0 <= probability <= 1.0:
        raise ValueError(
            f"brighten_probability 必须在 [0,1]，实际为: {probability}"
        )

    if direction == "random":
        if direction_seed is None:
            raise ValueError("direction=random 时必须有 light_direction_seed")
        first = float(np.random.default_rng(direction_seed).random())
        direction = "bright" if first < probability else "dark"

    ratio = _sample_range(rng, params.get("gain_ratio"), "gain_ratio")
    if ratio < 1.0:
        raise ValueError(f"gain_ratio 必须 >= 1，实际采样值: {ratio}")

    delta = _sample_range(rng, params.get("gamma_delta"), "gamma_delta")
    if not 0.0 <= delta < 1.0:
        raise ValueError(f"gamma_delta 必须在 [0,1)，实际采样值: {delta}")

    contrast = _sample_range(rng, params.get("contrast"), "contrast")
    if not 0.0 <= contrast <= 0.1:
        raise ValueError(f"contrast 必须在 [0,0.1]，实际采样值: {contrast}")

    max_exposure = _finite(
        params.get("max_exposure_increase", 0.03),
        "max_exposure_increase",
    )
    if max_exposure < 0.0:
        raise ValueError(
            f"max_exposure_increase 不能为负: {max_exposure}"
        )

    if direction == "bright":
        gain = ratio
        gamma = 1.0 - delta
    else:
        gain = 1.0 / ratio
        gamma = 1.0 + delta

    return {
        "direction": direction,
        "direction_seed": direction_seed,
        "brighten_probability": probability,
        "gain": float(gain),
        "gamma": float(gamma),
        "contrast": float(contrast),
        "max_exposure_increase": float(max_exposure),
    }


def _tone_scale(
    gain: float, gamma: float, contrast: float, direction: str
) -> np.ndarray:
    """构造 256 项 float32 比例表，索引为原图 max(R,G,B)。"""
    gain = _finite(gain, "gain")
    gamma = _finite(gamma, "gamma")
    contrast = _finite(contrast, "contrast")
    direction = str(direction).lower()
    if gain <= 0.0:
        raise ValueError(f"gain 必须为正数，实际为: {gain}")
    if gamma <= 0.0:
        raise ValueError(f"gamma 必须为正数，实际为: {gamma}")
    if not 0.0 <= contrast <= 0.1:
        raise ValueError(f"contrast 必须在 [0,0.1]，实际为: {contrast}")
    if direction not in ("bright", "dark"):
        raise ValueError(f"direction 必须是 bright/dark，实际为: {direction!r}")

    k = np.arange(256, dtype=np.float64)
    x = k / 255.0
    y = np.power(x, gamma)
    denominator = 1.0 + (gain - 1.0) * y
    if np.any(denominator <= 0.0):
        raise ValueError("tone 曲线分母非正，gain/gamma 组合非法")
    z = gain * y / denominator
    v = z + contrast * z * (1.0 - z) * (2.0 * z - 1.0)

    if direction == "bright":
        t = np.clip(v, x, 1.0)
    else:
        t = np.clip(v, 0.0, x)

    scale = np.ones(256, dtype=np.float32)
    nz = k > 0
    scale[nz] = (t[nz] / x[nz]).astype(np.float32)
    if not np.all(np.isfinite(scale)):
        raise ValueError("tone 比例表包含非有限值")
    return scale


def _render(image: np.ndarray, scale: np.ndarray, mix: float) -> np.ndarray:
    """按每个像素 max 通道查表，三通道共用同一比例并混合。"""
    _validate_image(image)
    scale = np.asarray(scale, dtype=np.float32)
    if scale.shape != (256,):
        raise ValueError(f"scale 必须是 256 项表，实际 shape={scale.shape}")
    mix = _finite(mix, "mix")
    if not 0.0 <= mix <= 1.0:
        raise ValueError(f"mix 必须在 [0,1]，实际为: {mix}")

    key = image.max(axis=2)  # uint8，0..255
    per_pixel = 1.0 + mix * (scale[key] - 1.0)
    out = np.rint(image.astype(np.float32) * per_pixel[..., None])
    np.clip(out, 0.0, 255.0, out=out)
    return out.astype(np.uint8)


def _exposure_ratios(image: np.ndarray) -> tuple[float, float]:
    """灰度 >=250 和 <=5 的像素占比，与 runner 的统计一致。"""
    _validate_image(image)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return float(np.mean(gray >= 250)), float(np.mean(gray <= 5))


def apply(
    image: np.ndarray, params: dict, rng: np.random.Generator
) -> tuple[np.ndarray, dict]:
    _validate_image(image)
    tone = _sample_tone(params, rng)
    scale = _tone_scale(
        tone["gain"], tone["gamma"], tone["contrast"], tone["direction"]
    )

    over_in, under_in = _exposure_ratios(image)
    threshold = tone["max_exposure_increase"]

    chosen_mix = 0.0
    out = None
    over_out, under_out = over_in, under_in
    for mix in _MIX_CANDIDATES:
        candidate = _render(image, scale, mix)
        candidate_over, candidate_under = _exposure_ratios(candidate)
        if (
            candidate_over - over_in <= threshold + 1e-12
            and candidate_under - under_in <= threshold + 1e-12
        ):
            chosen_mix = float(mix)
            out = candidate
            over_out, under_out = candidate_over, candidate_under
            break

    guard_identity = out is None
    if guard_identity:
        chosen_mix = 0.0
        out = image.copy()
        over_out, under_out = over_in, under_in

    applied = {
        "method": "global_tone",
        "algorithm_version": int(ALGORITHM_VERSION),
        "light_direction": tone["direction"],
        "light_direction_seed": tone["direction_seed"],
        "light_brighten_probability": tone["brighten_probability"],
        "light_gain": tone["gain"],
        "light_gamma": tone["gamma"],
        "light_contrast": tone["contrast"],
        "light_mix": float(chosen_mix),
        "light_max_exposure_increase": threshold,
        "light_over_in": float(over_in),
        "light_under_in": float(under_in),
        "light_over_out": float(over_out),
        "light_under_out": float(under_out),
        "lighting_guard_identity": bool(guard_identity),
        "light_guard_reason": (
            "lighting_guard_identity" if guard_identity else ""
        ),
        "input_size": [int(image.shape[1]), int(image.shape[0])],
        "output_size": [int(out.shape[1]), int(out.shape[0])],
    }
    return out, applied


def replay(image: np.ndarray, applied: dict) -> np.ndarray:
    """用 CSV/JSON 中的实际参数重建结果，不重新抽样。"""
    _validate_image(image)
    if applied.get("method") != "global_tone":
        raise ValueError(
            f"lighting.replay method 不匹配: {applied.get('method')!r}"
        )
    if int(applied.get("algorithm_version", -1)) != ALGORITHM_VERSION:
        raise ValueError(
            "lighting.replay algorithm_version 不匹配: "
            f"{applied.get('algorithm_version')!r}"
        )

    size = applied.get("input_size")
    if size is not None:
        if len(size) != 2 or [int(size[0]), int(size[1])] != [
            int(image.shape[1]),
            int(image.shape[0]),
        ]:
            raise ValueError(
                f"lighting.replay 输入尺寸不匹配: {size} vs "
                f"{[image.shape[1], image.shape[0]]}"
            )

    direction = str(applied["light_direction"])
    gain = _finite(applied["light_gain"], "light_gain")
    gamma = _finite(applied["light_gamma"], "light_gamma")
    contrast = _finite(applied["light_contrast"], "light_contrast")
    mix = _finite(applied["light_mix"], "light_mix")

    scale = _tone_scale(gain, gamma, contrast, direction)
    return _render(image, scale, mix)
