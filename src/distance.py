"""尺度泛化（Scale Generalization，模块名 distance）。

本模块包含两种方法：

1. **scale_pad**（原有基准）
   - 整幅图缩小后放回原尺寸画布；
   - 支持 reflect / replicate / blurred_reflect 填充；
   - blurred_reflect 对填充区模糊，并对内容/填充交界羽化。

2. **nonlinear_scale**（新增，基于 cv2.remap）
   - 图像中心区域按 center_scale 缩小；
   - 以中心为极点，径向坐标在 transition_ratio 内用三次 Hermite 平滑过渡，
     过渡区把外围内容平滑拉伸回边界；
   - 图像边界严格保持不动；
   - 映射连续、单调，构建时会检查，不允许折叠或镜像；
   - 不依赖反射填充、纯色填充、深度图、检测框或分割。

两者都是图像平面上的尺度泛化，**不是**真实 3D 距离/透视/相机位姿模拟。

接口
----
apply(image, params, rng) -> (augmented_image, applied_params)

image : np.ndarray, RGB, uint8
params: 当前等级配置；params["method"] 选择 scale_pad / nonlinear_scale
rng   : numpy.random.Generator（nonlinear_scale 为确定性映射，不使用随机数）
"""

from __future__ import annotations

import cv2
import numpy as np

_PADDING_MODES = {
    "reflect": cv2.BORDER_REFLECT_101,
    "replicate": cv2.BORDER_REPLICATE,
}

_INTERPOLATIONS = {
    "area": cv2.INTER_AREA,
    "linear": cv2.INTER_LINEAR,
    "cubic": cv2.INTER_CUBIC,
    "lanczos": cv2.INTER_LANCZOS4,
}

_REMAP_INTERPOLATIONS = {
    "nearest": cv2.INTER_NEAREST,
    "linear": cv2.INTER_LINEAR,
    "cubic": cv2.INTER_CUBIC,
    "lanczos": cv2.INTER_LANCZOS4,
}

_REMAP_BORDER_MODES = {
    # 映射本身始终在图像内；replicate 仅用于边界像素双线性插值的数值保护
    "replicate": cv2.BORDER_REPLICATE,
}


def _sample_range(rng: np.random.Generator, value, name: str) -> float:
    """从 [low, high] 均匀采样；若给的是标量则直接使用。"""
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    if isinstance(value, (list, tuple, np.ndarray)) and len(value) == 2:
        low, high = float(value[0]), float(value[1])
        if low > high:
            raise ValueError(f"{name} 的范围下界不能大于上界: {value}")
        return float(rng.uniform(low, high))
    raise ValueError(f"{name} 必须是标量或 [low, high]，实际为: {value!r}")


def _blurred_reflect_composite(
    resized: np.ndarray,
    top: int,
    bottom: int,
    left: int,
    right: int,
    padding_blur_sigma: float,
    feather_sigma: float,
) -> np.ndarray:
    """反射填充 + 填充区模糊 + 内容/填充交界羽化。"""
    reflected = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_REFLECT_101,
    )
    background = cv2.GaussianBlur(reflected, (0, 0), padding_blur_sigma)

    sharp = background.copy()
    h, w = sharp.shape[:2]
    new_h = h - top - bottom
    new_w = w - left - right
    sharp[top : top + new_h, left : left + new_w] = resized

    alpha = np.zeros((h, w), dtype=np.float32)
    alpha[top : top + new_h, left : left + new_w] = 1.0
    alpha = cv2.GaussianBlur(alpha, (0, 0), feather_sigma)

    a = alpha[..., None]
    out = (
        background.astype(np.float32) * (1.0 - a)
        + sharp.astype(np.float32) * a
    )
    return np.clip(out + 0.5, 0.0, 255.0).astype(np.uint8)


def _apply_scale_pad(
    image: np.ndarray, params: dict, rng: np.random.Generator
):
    """原有基准：整幅缩放 + 填充 + 轻微平移。"""
    h, w = image.shape[:2]

    scale = _sample_range(rng, params["scale_range"], "scale_range")
    scale = float(np.clip(scale, 0.05, 1.0))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    interp_name = str(params.get("interpolation", "area")).lower()
    if interp_name not in _INTERPOLATIONS:
        raise ValueError(
            f"不支持的 interpolation: {interp_name!r}，可选 {sorted(_INTERPOLATIONS)}"
        )
    resized = cv2.resize(
        image, (new_w, new_h), interpolation=_INTERPOLATIONS[interp_name]
    )

    shift_x_ratio = _sample_range(rng, params["shift_x_ratio"], "shift_x_ratio")
    shift_y_ratio = _sample_range(rng, params["shift_y_ratio"], "shift_y_ratio")
    shift_x = shift_x_ratio * w
    shift_y = shift_y_ratio * h

    left = int(round((w - new_w) / 2.0 + shift_x))
    top = int(round((h - new_h) / 2.0 + shift_y))
    left = min(max(left, 0), w - new_w)
    top = min(max(top, 0), h - new_h)
    right = w - new_w - left
    bottom = h - new_h - top

    padding_mode = str(params.get("padding_mode", "blurred_reflect")).lower()
    if padding_mode != "blurred_reflect" and padding_mode not in _PADDING_MODES:
        raise ValueError(
            f"不支持的 padding_mode: {padding_mode!r}，"
            f"可选 ['blurred_reflect'] + {sorted(_PADDING_MODES)}"
        )

    content_area_ratio = float(new_w * new_h) / float(w * h)
    padding_area_ratio = 1.0 - content_area_ratio

    padding_blur_sigma = 0.0
    feather_sigma = 0.0
    if padding_mode == "blurred_reflect":
        short_side = float(min(h, w))
        padding_blur_sigma = max(
            1.0,
            float(params.get("padding_blur_sigma_ratio", 0.006)) * short_side,
        )
        feather_sigma = max(
            1.0,
            float(params.get("feather_sigma_ratio", 0.0025)) * short_side,
        )
        out = _blurred_reflect_composite(
            resized,
            top,
            bottom,
            left,
            right,
            padding_blur_sigma,
            feather_sigma,
        )
    else:
        out = cv2.copyMakeBorder(
            resized,
            top,
            bottom,
            left,
            right,
            _PADDING_MODES[padding_mode],
        )

    if out.shape[:2] != (h, w):
        raise RuntimeError(f"distance 输出尺寸异常: {out.shape[:2]} != {(h, w)}")
    if out.dtype != np.uint8:
        out = np.clip(out, 0, 255).astype(np.uint8)

    centered_left = (w - new_w) / 2.0
    centered_top = (h - new_h) / 2.0
    offset_x = left - centered_left
    offset_y = top - centered_top

    applied = {
        "method": "scale_pad",
        "scale_factor": round(new_w / w, 6),
        "scale_factor_y": round(new_h / h, 6),
        "requested_scale": round(scale, 6),
        "content_size": [int(new_w), int(new_h)],
        "content_area_ratio": round(content_area_ratio, 6),
        "padding_area_ratio": round(padding_area_ratio, 6),
        "offset_x": round(float(offset_x), 3),
        "offset_y": round(float(offset_y), 3),
        "offset_x_ratio": round(float(offset_x / w), 6),
        "offset_y_ratio": round(float(offset_y / h), 6),
        "requested_shift_x_ratio": round(float(shift_x_ratio), 6),
        "requested_shift_y_ratio": round(float(shift_y_ratio), 6),
        "padding_mode": padding_mode,
        "padding_blur_sigma": round(float(padding_blur_sigma), 3),
        "feather_sigma": round(float(feather_sigma), 3),
        "paste_position": [int(left), int(top)],
        "padding_pixels": {
            "top": int(top),
            "bottom": int(bottom),
            "left": int(left),
            "right": int(right),
        },
        "interpolation": interp_name,
        "input_size": [int(w), int(h)],
        "output_size": [int(w), int(h)],
    }
    return out, applied


def _radial_mapping(
    t: np.ndarray, scale: float, transition: float
) -> np.ndarray:
    """径向输入坐标 M(t)，t 为输出半径 / 边界距离。

    在 [0, t0] 上使用三次 Hermite：
        M(0) = 0, M(t0) = t0,
        M'(0) = 1 / scale, M'(t0) = 1
    t >= t0 时 M(t) = t（边界恒等映射）。

    t0 = transition。对于 0.25 < scale <= 1 且 0 < t0 <= 1，M 严格单调。
    """
    t = np.asarray(t, dtype=np.float64)
    t0 = float(transition)
    q = np.clip(t / t0, 0.0, 1.0)
    h10 = q**3 - 2.0 * q**2 + q
    h01 = -2.0 * q**3 + 3.0 * q**2
    h11 = q**3 - q**2
    mapped = t0 * (h10 / scale + h01 + h11)
    return np.where(t < t0, mapped, t)


def _build_nonlinear_maps(
    height: int,
    width: int,
    center: tuple[float, float],
    scale: float,
    transition: float,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """构建 cv2.remap 的连续、单调、边界固定的径向映射。"""
    cx = float(center[0]) * (width - 1)
    cy = float(center[1]) * (height - 1)

    xs = np.arange(width, dtype=np.float32)
    ys = np.arange(height, dtype=np.float32)
    dx, dy = np.meshgrid(xs - cx, ys - cy)
    r = np.sqrt(dx * dx + dy * dy)

    eps = 1e-6
    tx = np.full((height, width), np.inf, dtype=np.float32)
    ty = np.full((height, width), np.inf, dtype=np.float32)

    pos_x = dx > eps
    neg_x = dx < -eps
    tx[pos_x] = r[pos_x] * (width - 1 - cx) / dx[pos_x]
    tx[neg_x] = r[neg_x] * (0.0 - cx) / dx[neg_x]

    pos_y = dy > eps
    neg_y = dy < -eps
    ty[pos_y] = r[pos_y] * (height - 1 - cy) / dy[pos_y]
    ty[neg_y] = r[neg_y] * (0.0 - cy) / dy[neg_y]

    boundary = np.minimum(tx, ty)
    t = np.divide(r, boundary, out=np.zeros_like(r), where=boundary > 0)
    np.clip(t, 0.0, 1.0, out=t)

    mapped = _radial_mapping(t, scale, transition).astype(np.float32)
    # 映射因子：输入半径 / 输出半径
    factor = np.divide(
        mapped,
        t,
        out=np.full_like(t, 1.0 / scale, dtype=np.float32),
        where=t > 1e-8,
    )
    map_x = (cx + dx * factor).astype(np.float32)
    map_y = (cy + dy * factor).astype(np.float32)

    # 单调性检查：绝不允许折叠
    t_probe = np.linspace(0.0, 1.0, 4097)
    mapped_probe = _radial_mapping(t_probe, scale, transition)
    if not np.all(np.diff(mapped_probe) > 0.0):
        raise ValueError(
            "nonlinear_scale 径向映射不是严格单调的；"
            f"请检查 center_scale={scale} 与 transition_ratio={transition}"
        )
    if abs(float(mapped_probe[0])) > 1e-9 or abs(
        float(mapped_probe[-1]) - 1.0
    ) > 1e-9:
        raise ValueError("nonlinear_scale 映射端点必须满足 M(0)=0, M(1)=1")

    # 边界必须严格不动
    boundary_error = max(
        float(np.max(np.abs(map_x[0, :] - np.arange(width)))),
        float(np.max(np.abs(map_x[-1, :] - np.arange(width)))),
        float(np.max(np.abs(map_y[:, 0] - np.arange(height)))),
        float(np.max(np.abs(map_y[:, -1] - np.arange(height)))),
        float(np.max(np.abs(map_y[0, :]))),
        float(np.max(np.abs(map_y[-1, :] - (height - 1)))),
        float(np.max(np.abs(map_x[:, 0]))),
        float(np.max(np.abs(map_x[:, -1] - (width - 1)))),
    )

    # 不允许依赖边界外采样/填充
    tolerance = 1e-3
    oob = int(
        np.count_nonzero(
            (map_x < -tolerance)
            | (map_x > width - 1 + tolerance)
            | (map_y < -tolerance)
            | (map_y > height - 1 + tolerance)
        )
    )
    if oob:
        raise RuntimeError(
            f"nonlinear_scale 映射越界像素数={oob}，拒绝使用边界填充"
        )
    np.clip(map_x, 0.0, width - 1, out=map_x)
    np.clip(map_y, 0.0, height - 1, out=map_y)

    stats = {
        "mapping_monotonic": True,
        "boundary_max_error_px": round(boundary_error, 6),
        "out_of_bounds_pixels": oob,
        "center_px": [round(cx, 3), round(cy, 3)],
    }
    return map_x, map_y, stats


def _apply_nonlinear_scale(image: np.ndarray, params: dict):
    """非线性尺度泛化：中心缩小、外围平滑过渡、边界固定。"""
    h, w = image.shape[:2]
    nonlinear = params.get("nonlinear", {}) or {}

    center = nonlinear.get("center", params.get("center", [0.5, 0.5]))
    if not (isinstance(center, (list, tuple, np.ndarray)) and len(center) == 2):
        raise ValueError(f"nonlinear_scale center 必须是 [x, y]，实际为: {center!r}")
    center_x, center_y = float(center[0]), float(center[1])
    if not (0.0 < center_x < 1.0 and 0.0 < center_y < 1.0):
        raise ValueError(
            f"nonlinear_scale center 必须在 (0,1) 内，实际为: {center!r}"
        )

    try:
        scale = float(params["center_scale"])
    except KeyError as exc:
        raise ValueError("nonlinear_scale 需要 center_scale 参数") from exc
    if not (0.0 < scale <= 1.0):
        raise ValueError(f"center_scale 必须在 (0,1] 内，实际为: {scale}")

    transition = float(
        nonlinear.get(
            "transition_ratio", params.get("transition_ratio", 0.7)
        )
    )
    if not (0.0 < transition <= 1.0):
        raise ValueError(
            f"transition_ratio 必须在 (0,1] 内，实际为: {transition}"
        )

    interp_name = str(
        nonlinear.get("interpolation", params.get("interpolation", "linear"))
    ).lower()
    if interp_name not in _REMAP_INTERPOLATIONS:
        raise ValueError(
            f"不支持的 nonlinear interpolation: {interp_name!r}，"
            f"可选 {sorted(_REMAP_INTERPOLATIONS)}"
        )
    border_name = str(nonlinear.get("border_mode", "replicate")).lower()
    if border_name not in _REMAP_BORDER_MODES:
        raise ValueError(
            f"不支持的 nonlinear border_mode: {border_name!r}；"
            "映射必须保持在图像内，仅允许 replicate 数值保护"
        )

    map_x, map_y, stats = _build_nonlinear_maps(
        h, w, (center_x, center_y), scale, transition
    )

    out = cv2.remap(
        image,
        map_x,
        map_y,
        interpolation=_REMAP_INTERPOLATIONS[interp_name],
        borderMode=_REMAP_BORDER_MODES[border_name],
    )
    if out.shape != image.shape:
        raise RuntimeError(
            f"nonlinear_scale 输出尺寸异常: {out.shape} != {image.shape}"
        )
    if out.dtype != np.uint8:
        out = np.clip(out, 0, 255).astype(np.uint8)

    applied = {
        "method": "nonlinear_scale",
        "center": [center_x, center_y],
        "center_px": stats["center_px"],
        "center_scale": round(scale, 6),
        "transition_ratio": round(transition, 6),
        "mapping_monotonic": bool(stats["mapping_monotonic"]),
        "boundary_max_error_px": stats["boundary_max_error_px"],
        "out_of_bounds_pixels": int(stats["out_of_bounds_pixels"]),
        "interpolation": interp_name,
        "border_mode": border_name,
        # 复用 CSV 的尺度字段
        "scale_factor": round(scale, 6),
        "scale_factor_y": round(scale, 6),
        # 非线性映射没有填充区
        "padding_mode": "none",
        "content_area_ratio": 1.0,
        "padding_area_ratio": 0.0,
        "padding_blur_sigma": 0.0,
        "feather_sigma": 0.0,
        "input_size": [int(w), int(h)],
        "output_size": [int(w), int(h)],
    }
    return out, applied


def apply(image: np.ndarray, params: dict, rng: np.random.Generator):
    """按 params['method'] 选择 scale_pad 或 nonlinear_scale。"""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"distance 需要 HxWx3 的 RGB 图像，实际形状: {image.shape}")
    if image.dtype != np.uint8:
        raise ValueError(f"distance 需要 uint8 图像，实际 dtype: {image.dtype}")

    method = str(params.get("method", "scale_pad")).lower()
    if method in ("scale_pad", "scale_generalization"):
        return _apply_scale_pad(image, params, rng)
    if method == "nonlinear_scale":
        return _apply_nonlinear_scale(image, params)
    raise ValueError(
        f"不支持的 distance method: {method!r}，"
        "可选 ['scale_pad', 'nonlinear_scale']"
    )
