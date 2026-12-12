"""局部叶影 / 细枝阴影泛化（Local Foliage Shadow）。

流程：
1. 在低分辨率掩膜坐标系生成一簇有方向关系的叶片多边形和可选细枝折线；
2. 只对掩膜做高斯模糊，再把掩膜插值回原图尺寸；
3. 用 float 掩膜对原图做一次局部乘法衰减。

同一张图片的 weak/medium/strong 使用同一 shadow_mask_seed，因此几何和掩膜
完全一致；等级只改变 shadow_strength。原始 RGB 从不缩放、不被原地修改。
"""

from __future__ import annotations

import math

import cv2
import numpy as np

ALGORITHM_VERSION = 2
_SUPPORT_MAX = 0.65
_ZERO_CUTOFF = 1.0 / 255.0
_MIN_MASK_SIDE = 8

_BORDER_MODES = {"replicate": cv2.BORDER_REPLICATE}
_INTERPOLATIONS = {"linear": cv2.INTER_LINEAR}


def _validate_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray):
        raise TypeError("shadow 输入必须是 numpy.ndarray")
    if (
        image.ndim != 3
        or image.shape[0] <= 0
        or image.shape[1] <= 0
        or image.shape[2] != 3
    ):
        raise ValueError(f"shadow 需要非空 HxWx3 RGB 图像，实际 shape={image.shape}")
    if image.dtype != np.uint8:
        raise ValueError(f"shadow 需要 uint8 图像，实际 dtype={image.dtype}")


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


def _sample_int_range(rng: np.random.Generator, value, name: str) -> int:
    """整数闭区间采样。"""
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (list, tuple, np.ndarray)) and len(value) == 2:
        if not all(isinstance(v, (int, np.integer)) for v in value):
            raise ValueError(
                f"{name} 必须是整数闭区间 [low, high]，实际为: {value!r}"
            )
        low, high = int(value[0]), int(value[1])
        if low > high:
            raise ValueError(f"{name} 范围下界不能大于上界: {value!r}")
        return int(rng.integers(low, high + 1))
    raise ValueError(f"{name} 必须是整数或 [low, high]，实际为: {value!r}")


def _validate_pair(
    value, name: str, *, lower: float, upper: float, include_upper: bool = True
) -> tuple[float, float]:
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != 2:
        raise ValueError(f"{name} 必须是 [low, high]，实际为: {value!r}")
    low = _finite(value[0], name)
    high = _finite(value[1], name)
    if low > high:
        raise ValueError(f"{name} 范围下界不能大于上界: {value!r}")
    if low <= lower:
        raise ValueError(f"{name} 下界必须 > {lower}，实际为: {value!r}")
    if include_upper:
        if high > upper:
            raise ValueError(f"{name} 上界必须 <= {upper}，实际为: {value!r}")
    elif high >= upper:
        raise ValueError(f"{name} 上界必须 < {upper}，实际为: {value!r}")
    return low, high


def _sample_geometry(
    mask_hw: tuple[int, int], params: dict, mask_rng: np.random.Generator
) -> dict:
    """在低分辨率掩膜坐标系生成叶簇和可选枝条的几何。"""
    h, w = int(mask_hw[0]), int(mask_hw[1])
    if h <= 0 or w <= 0:
        raise ValueError(f"mask_hw 必须为正，实际为: {(h, w)}")
    D = float(min(h, w))

    sigma_range = _validate_pair(
        params.get("sigma_ratio"), "sigma_ratio", lower=0.0, upper=1.0
    )
    radius_range = _validate_pair(
        params.get("leaf_radius_ratio", [0.14, 0.24]),
        "leaf_radius_ratio",
        lower=0.0,
        upper=1.0,
    )
    branch_probability = _finite(
        params.get("branch_probability"), "branch_probability"
    )
    if not 0.0 <= branch_probability <= 1.0:
        raise ValueError(
            "branch_probability 必须在 [0,1]，实际为: "
            f"{branch_probability}"
        )

    # 约三分之一候选从画面边缘伸入，其余在中心区域
    edge_entry = float(mask_rng.random()) < (1.0 / 3.0)
    if edge_entry:
        side = int(mask_rng.integers(0, 4))
        edge_distance = float(mask_rng.uniform(0.06 * D, 0.14 * D))
        along = float(mask_rng.uniform(0.20, 0.80))
        if side == 0:  # left
            center_x = edge_distance
            center_y = along * h
            normal_deg = 0.0
        elif side == 1:  # right
            center_x = (w - 1) - edge_distance
            center_y = along * h
            normal_deg = 180.0
        elif side == 2:  # top
            center_x = along * w
            center_y = edge_distance
            normal_deg = 90.0
        else:  # bottom
            center_x = along * w
            center_y = (h - 1) - edge_distance
            normal_deg = 270.0
        axis_deg = (
            normal_deg + float(mask_rng.uniform(-35.0, 35.0))
        ) % 180.0
    else:
        center_x = float(mask_rng.uniform(0.15 * w, 0.85 * w))
        center_y = float(mask_rng.uniform(0.15 * h, 0.85 * h))
        axis_deg = float(mask_rng.uniform(0.0, 180.0))

    theta = math.radians(axis_deg)
    u = np.array([math.cos(theta), math.sin(theta)], dtype=np.float64)
    n = np.array([-math.sin(theta), math.cos(theta)], dtype=np.float64)
    cluster = np.array([center_x, center_y], dtype=np.float64)

    leaf_count = _sample_int_range(
        mask_rng, params.get("leaf_count"), "leaf_count"
    )
    if leaf_count < 1:
        raise ValueError(f"leaf_count 必须 >= 1，实际为: {leaf_count}")
    if leaf_count > 1:
        axial_positions = np.linspace(-0.42 * D, 0.42 * D, leaf_count)
    else:
        axial_positions = np.array([0.0], dtype=np.float64)

    polygons = []
    for i in range(leaf_count):
        axial = float(axial_positions[i]) + float(
            mask_rng.uniform(-0.025 * D, 0.025 * D)
        )
        side = -1.0 if i % 2 == 0 else 1.0
        normal_offset = side * float(mask_rng.uniform(0.04 * D, 0.16 * D))
        leaf_center = cluster + u * axial + n * normal_offset

        semi_major = float(
            mask_rng.uniform(radius_range[0], radius_range[1]) * D
        )
        semi_minor = float(mask_rng.uniform(0.45, 0.75)) * semi_major
        leaf_rotation = theta + math.radians(
            side * float(mask_rng.uniform(25.0, 65.0))
        )
        delta = float(mask_rng.uniform(-0.35, 0.35))

        points = []
        for k in range(32):
            phi = 2.0 * math.pi * k / 32.0
            rho = (
                1.0
                + 0.12 * math.cos(5.0 * phi + delta)
                + 0.07 * math.cos(phi)
                + float(mask_rng.uniform(-0.035, 0.035))
            )
            px = semi_major * rho * math.cos(phi)
            py = semi_minor * rho * math.sin(phi)
            rx = px * math.cos(leaf_rotation) - py * math.sin(leaf_rotation)
            ry = px * math.sin(leaf_rotation) + py * math.cos(leaf_rotation)
            points.append(
                [
                    int(round(leaf_center[0] + rx)),
                    int(round(leaf_center[1] + ry)),
                ]
            )
        polygons.append(points)

    branch_points = []
    branch_width = 0
    if float(mask_rng.random()) < branch_probability:
        for axial in (-0.65, -0.25, 0.20, 0.65):
            deviation = float(mask_rng.uniform(-0.035 * D, 0.035 * D))
            point = cluster + u * (axial * D) + n * deviation
            branch_points.append(
                [int(round(point[0])), int(round(point[1]))]
            )
        branch_width = max(
            1, int(round(float(mask_rng.uniform(0.006, 0.016)) * D))
        )

    sigma = max(
        0.6, D * float(mask_rng.uniform(sigma_range[0], sigma_range[1]))
    )
    kernel_size = int(2 * math.ceil(3.0 * sigma) + 1)

    return {
        "mask_size_xy": [int(w), int(h)],
        "polygons_xy": polygons,
        "branch_points_xy": branch_points,
        "branch_width_px": int(branch_width),
        "axis_deg": float(axis_deg),
        "sigma_px": float(sigma),
        "kernel_size_px": int(kernel_size),
        "border_mode": "replicate",
        "interpolation": "linear",
        "zero_cutoff": float(_ZERO_CUTOFF),
        "leaf_count": int(leaf_count),
    }


def _render_mask(image_hw: tuple[int, int], geometry: dict) -> np.ndarray:
    """按记录几何重画低分辨率掩膜，柔化并放回原图尺寸。"""
    H, W = int(image_hw[0]), int(image_hw[1])
    if H <= 0 or W <= 0:
        raise ValueError(f"image_hw 必须为正，实际为: {(H, W)}")

    mask_w, mask_h = (int(v) for v in geometry["mask_size_xy"])
    if mask_w <= 0 or mask_h <= 0:
        raise ValueError(f"mask_size_xy 非法: {geometry['mask_size_xy']!r}")

    mask = np.zeros((mask_h, mask_w), dtype=np.float32)
    for polygon in geometry.get("polygons_xy", []):
        pts = np.asarray(polygon, dtype=np.int32)
        if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 3:
            raise ValueError("polygons_xy 中存在非法多边形")
        cv2.fillPoly(mask, [pts], 1.0, lineType=cv2.LINE_8)

    branch_points = geometry.get("branch_points_xy", [])
    branch_width = int(geometry.get("branch_width_px", 0))
    if branch_points and branch_width > 0:
        pts = np.asarray(branch_points, dtype=np.int32)
        if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 2:
            raise ValueError("branch_points_xy 非法")
        cv2.polylines(
            mask,
            [pts],
            isClosed=False,
            color=1.0,
            thickness=branch_width,
            lineType=cv2.LINE_8,
        )

    border_name = str(geometry.get("border_mode", "replicate")).lower()
    if border_name not in _BORDER_MODES:
        raise ValueError(f"不支持的 shadow border_mode: {border_name!r}")
    interp_name = str(geometry.get("interpolation", "linear")).lower()
    if interp_name not in _INTERPOLATIONS:
        raise ValueError(f"不支持的 shadow interpolation: {interp_name!r}")

    sigma = _finite(geometry.get("sigma_px"), "sigma_px")
    kernel_size = int(geometry.get("kernel_size_px"))
    if sigma <= 0.0 or kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError(
            f"sigma/kernel 非法: sigma={sigma}, kernel={kernel_size}"
        )

    mask = cv2.GaussianBlur(
        mask,
        (kernel_size, kernel_size),
        sigmaX=sigma,
        sigmaY=sigma,
        borderType=_BORDER_MODES[border_name],
    )
    mask = cv2.resize(
        mask, (W, H), interpolation=_INTERPOLATIONS[interp_name]
    )
    np.clip(mask, 0.0, 1.0, out=mask)
    cutoff = _finite(geometry.get("zero_cutoff", _ZERO_CUTOFF), "zero_cutoff")
    mask[mask < cutoff] = 0.0
    return mask.astype(np.float32)


def _make_mask(
    image_hw: tuple[int, int], params: dict
) -> tuple[np.ndarray, dict]:
    """用 shadow_mask_seed 生成共享软掩膜；失败达到上限则报错。"""
    H, W = int(image_hw[0]), int(image_hw[1])
    if H <= 0 or W <= 0:
        raise ValueError(f"image_hw 必须为正，实际为: {(H, W)}")

    raw_long_side = params.get("mask_long_side")
    if raw_long_side is None:
        raise ValueError("mask_long_side 必须为正整数")
    try:
        mask_long_side = int(raw_long_side)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"mask_long_side 必须为正整数，实际为: {raw_long_side!r}"
        ) from exc
    if mask_long_side <= 0:
        raise ValueError(
            f"mask_long_side 必须为正整数，实际为: {mask_long_side}"
        )
    q = min(1.0, float(mask_long_side) / float(max(H, W)))
    mask_h = max(1, int(round(H * q)))
    mask_w = max(1, int(round(W * q)))
    D = min(mask_h, mask_w)
    if D < _MIN_MASK_SIDE:
        raise ValueError(
            "图像过小，无法构造有效局部阴影区域: "
            f"mask_size={(mask_w, mask_h)}, D={D}"
        )

    coverage = _validate_pair(
        params.get("coverage_range"),
        "coverage_range",
        lower=0.0,
        upper=1.0,
        include_upper=False,
    )
    raw_attempts = params.get("max_attempts")
    if raw_attempts is None:
        raise ValueError("max_attempts 必须为正整数")
    try:
        max_attempts = int(raw_attempts)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"max_attempts 必须为正整数，实际为: {raw_attempts!r}"
        ) from exc
    if max_attempts <= 0:
        raise ValueError(f"max_attempts 必须为正整数，实际为: {max_attempts}")

    seed = params.get("shadow_mask_seed")
    if seed is None:
        raise ValueError("shadow 需要 shadow_mask_seed")
    try:
        seed = int(seed)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"shadow_mask_seed 必须是整数，实际为: {seed!r}"
        ) from exc
    if seed < 0:
        raise ValueError(f"shadow_mask_seed 不能为负: {seed}")

    mask_rng = np.random.default_rng(seed)
    last_coverage = 0.0
    last_support = 0.0
    last_attempt = 0
    for attempt in range(1, max_attempts + 1):
        geometry = _sample_geometry((mask_h, mask_w), params, mask_rng)
        mask = _render_mask((H, W), geometry)
        cov = float(np.mean(mask >= 0.5))
        support = float(np.mean(mask > 0.0))
        last_coverage, last_support, last_attempt = cov, support, attempt
        if coverage[0] <= cov <= coverage[1] and support <= _SUPPORT_MAX:
            info = {
                "geometry": geometry,
                "coverage": cov,
                "support": support,
                "attempts": attempt,
            }
            return mask, info

    raise RuntimeError(
        "shadow 在 max_attempts 后仍未生成合格掩膜: "
        f"attempts={last_attempt}, coverage={last_coverage:.4f}, "
        f"support={last_support:.4f}, required_coverage={coverage}, "
        f"support_max={_SUPPORT_MAX}"
    )


def _smoothstep(x, lo: float, hi: float) -> np.ndarray:
    """连续 smoothstep；0 ≤ lo < hi ≤ 255。"""
    lo = _finite(lo, "smoothstep.lo")
    hi = _finite(hi, "smoothstep.hi")
    if not (0.0 <= lo < hi <= 255.0):
        raise ValueError(
            f"smoothstep 范围必须满足 0 ≤ lo < hi ≤ 255，实际为: {(lo, hi)}"
        )
    values = np.asarray(x, dtype=np.float32)
    t = np.clip((values - lo) / (hi - lo), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _validate_255_pair(value, name: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != 2:
        raise ValueError(f"{name} 必须是 [low, high]，实际为: {value!r}")
    lo = _finite(value[0], name)
    hi = _finite(value[1], name)
    if not (0.0 <= lo < hi <= 255.0):
        raise ValueError(
            f"{name} 必须满足 0 ≤ low < high ≤ 255，实际为: {value!r}"
        )
    return lo, hi


def _normalise_tone_guard(tone_guard) -> dict | None:
    if tone_guard is None:
        return None
    if not isinstance(tone_guard, dict):
        raise ValueError(f"tone_guard 必须是字典或 null，实际为: {tone_guard!r}")
    dark_lo, dark_hi = _validate_255_pair(
        tone_guard.get("dark_range"), "tone_guard.dark_range"
    )
    highlight_lo, highlight_hi = _validate_255_pair(
        tone_guard.get("highlight_range"), "tone_guard.highlight_range"
    )
    dark_floor = _finite(
        tone_guard.get("dark_floor"), "tone_guard.dark_floor"
    )
    if not 0.0 <= dark_floor <= 1.0:
        raise ValueError(
            "tone_guard.dark_floor 必须在 [0,1]，实际为: "
            f"{dark_floor}"
        )
    return {
        "dark_range": [float(dark_lo), float(dark_hi)],
        "dark_floor": float(dark_floor),
        "highlight_range": [float(highlight_lo), float(highlight_hi)],
    }


def _receiver_weight(image: np.ndarray, tone_guard) -> np.ndarray:
    """按原图亮度生成连续接收权重；缺失护栏时全 1。"""
    _validate_image(image)
    guard = _normalise_tone_guard(tone_guard)
    if guard is None:
        return np.ones(image.shape[:2], dtype=np.float32)

    rgb = image.astype(np.float32)
    luminance = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    dark_lo, dark_hi = guard["dark_range"]
    highlight_lo, highlight_hi = guard["highlight_range"]
    dark_floor = guard["dark_floor"]

    dark_weight = dark_floor + (1.0 - dark_floor) * _smoothstep(
        luminance, dark_lo, dark_hi
    )
    highlight_weight = 1.0 - _smoothstep(
        luminance, highlight_lo, highlight_hi
    )
    return (dark_weight * highlight_weight).astype(np.float32)


def _blend(
    image: np.ndarray,
    mask: np.ndarray,
    strength: float,
    tone_guard=None,
) -> np.ndarray:
    _validate_image(image)
    mask = np.asarray(mask, dtype=np.float32)
    if mask.shape != image.shape[:2]:
        raise ValueError(
            f"shadow mask 尺寸不匹配: {mask.shape} vs {image.shape[:2]}"
        )
    if not np.all(np.isfinite(mask)):
        raise ValueError("shadow mask 包含非有限值")
    strength = _finite(strength, "strength")
    if not 0.0 < strength < 1.0:
        raise ValueError(f"shadow strength 必须在 (0,1)，实际为: {strength}")

    receiver = _receiver_weight(image, tone_guard)
    effective = mask * receiver
    out = image.astype(np.float32) * (
        1.0 - strength * effective[..., None]
    )
    out = np.rint(out)
    np.clip(out, 0.0, 255.0, out=out)
    return out.astype(np.uint8)


def apply(
    image: np.ndarray, params: dict, rng: np.random.Generator
) -> tuple[np.ndarray, dict]:
    _validate_image(image)
    if not isinstance(rng, np.random.Generator):
        raise TypeError("shadow 需要 numpy.random.Generator")

    mask, info = _make_mask(image.shape[:2], params)
    strength = _sample_range(rng, params.get("strength"), "strength")
    if not 0.0 < strength < 1.0:
        raise ValueError(f"shadow strength 必须在 (0,1)，实际采样值: {strength}")

    tone_guard = _normalise_tone_guard(params.get("tone_guard"))
    out = _blend(image, mask, strength, tone_guard)
    geometry = info["geometry"]

    applied = {
        "method": "foliage_shadow",
        "algorithm_version": int(ALGORITHM_VERSION),
        "shadow_mask_seed": int(params["shadow_mask_seed"]),
        "shadow_strength": float(strength),
        "shadow_coverage": float(info["coverage"]),
        "shadow_support": float(info["support"]),
        "shadow_attempts": int(info["attempts"]),
        "shadow_sigma_px": float(geometry["sigma_px"]),
        "shadow_leaf_count": int(geometry["leaf_count"]),
        "shadow_branch_width_px": int(geometry["branch_width_px"]),
        "tone_guard": tone_guard,
        "geometry": geometry,
        "input_size": [int(image.shape[1]), int(image.shape[0])],
        "output_size": [int(out.shape[1]), int(out.shape[0])],
    }
    return out, applied


def replay(image: np.ndarray, applied: dict) -> np.ndarray:
    """用 CSV/JSON 中记录的几何和强度重放，不重新抽样。"""
    _validate_image(image)
    if applied.get("method") != "foliage_shadow":
        raise ValueError(
            f"shadow.replay method 不匹配: {applied.get('method')!r}"
        )
    version = int(applied.get("algorithm_version", -1))
    if version not in (1, 2):
        raise ValueError(
            "shadow.replay algorithm_version 必须是 1 或 2，实际为: "
            f"{applied.get('algorithm_version')!r}"
        )

    size = applied.get("input_size")
    if size is not None:
        if len(size) != 2 or [int(size[0]), int(size[1])] != [
            int(image.shape[1]),
            int(image.shape[0]),
        ]:
            raise ValueError(
                f"shadow.replay 输入尺寸不匹配: {size} vs "
                f"{[image.shape[1], image.shape[0]]}"
            )

    geometry = applied.get("geometry")
    if not isinstance(geometry, dict):
        raise ValueError("shadow.replay 需要 geometry")
    strength = _finite(applied.get("shadow_strength"), "shadow_strength")
    if not 0.0 < strength < 1.0:
        raise ValueError(f"shadow strength 必须在 (0,1)，实际为: {strength}")

    if version == 1:
        tone_guard = None
    else:
        if "tone_guard" not in applied:
            raise ValueError("shadow.replay v2 缺少 tone_guard 字段")
        tone_guard = _normalise_tone_guard(applied.get("tone_guard"))

    mask = _render_mask(image.shape[:2], geometry)
    return _blend(image, mask, strength, tone_guard)
