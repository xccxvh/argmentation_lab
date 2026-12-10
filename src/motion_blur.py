"""运动模糊泛化（Motion Blur Generalization）。

目的
----
小车速度约 0.5 m/s，果园路面不平整，图像会出现轻微、方向不完全固定的
动态模糊。本模块只做轻到中度模糊，避免把果穗拖成无法辨认的亮带。

参考分辨率换算
--------------
卷积核不再直接使用原图像素单位，而是使用“参考分辨率下的模糊长度”：

    source_kernel = kernel_length_ref * max(H, W) / reference_long_side

其中：
- kernel_length_ref 是在 reference_long_side（默认 640，对齐 YOLO 输入）下
  期望的模糊长度；
- 在源图上生成卷积核时按图像最长边自动放大，保证图像缩放到 640 后仍具有
  可比较的模糊强度。

两种模式
--------
linear
    构造一条长度约为 source_kernel 的直线，按 angle 旋转后归一化，
    再用 cv2.filter2D 做方向卷积。angle=0° 表示水平方向。

shake_like
    构造一条由 3~4 段短折线组成的轻微不规则轨迹（每段方向在主方向上
    有 ±shake_jitter_deg 抖动），作为卷积核。算法源码保留；本轮 YAML
    三个等级统一使用 linear，不启用 shake_like。

接口
----
apply(image, params, rng) -> (augmented_image, applied_params)
"""

from __future__ import annotations

import cv2
import numpy as np

_BORDER_MODES = {
    "reflect": cv2.BORDER_REFLECT_101,
    "replicate": cv2.BORDER_REPLICATE,
}


def _sample_range(rng: np.random.Generator, value, name: str) -> float:
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    if isinstance(value, (list, tuple, np.ndarray)) and len(value) == 2:
        low, high = float(value[0]), float(value[1])
        if low > high:
            raise ValueError(f"{name} 的范围下界不能大于上界: {value}")
        return float(rng.uniform(low, high))
    raise ValueError(f"{name} 必须是标量或 [low, high]，实际为: {value!r}")


def _sample_angle(params: dict, rng: np.random.Generator) -> float:
    """支持两种配置：
    - angle: [low, high]         在单个角度带内均匀采样
    - angle_bands: [[a,b],[c,d]] 先随机选一个角度带，再在带内采样
    """
    if "angle_bands" in params:
        bands = params["angle_bands"]
        if not bands:
            raise ValueError("angle_bands 不能为空")
        idx = int(rng.integers(0, len(bands)))
        band = bands[idx]
        if len(band) != 2:
            raise ValueError(f"angle_bands 中每个元素必须是 [low, high]: {band!r}")
        return float(rng.uniform(float(band[0]), float(band[1])))
    if "angle" in params:
        return _sample_range(rng, params["angle"], "angle")
    raise ValueError("motion_blur 需要 angle 或 angle_bands 参数")


def _sample_mode(params: dict, rng: np.random.Generator) -> str:
    value = params.get("mode", "linear")
    if isinstance(value, str):
        mode = value
    elif isinstance(value, (list, tuple, np.ndarray)) and len(value) > 0:
        mode = str(value[int(rng.integers(0, len(value)))])
    else:
        raise ValueError(f"mode 配置非法: {value!r}")
    if mode not in ("linear", "shake_like"):
        raise ValueError(
            f"不支持的 mode: {mode!r}，可选 ['linear', 'shake_like']"
        )
    return mode


def _crop_and_normalize(kernel: np.ndarray) -> np.ndarray:
    """裁掉卷积核周围的零边，并归一化为和为 1。"""
    mask = kernel > 1e-6
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        raise RuntimeError("生成了全零卷积核")
    kernel = kernel[
        int(ys.min()) : int(ys.max()) + 1,
        int(xs.min()) : int(xs.max()) + 1,
    ]
    total = float(kernel.sum())
    if total <= 1e-8:
        raise RuntimeError("卷积核权重之和为 0")
    return (kernel / total).astype(np.float32)


def _linear_kernel(length: int, angle_deg: float):
    """长度 length 的直线，绕中心旋转 angle_deg。"""
    length = max(3, int(length))
    # 画布需容纳任意角度下的线段
    size = int(np.ceil(length * np.sqrt(2.0))) + 1
    if size % 2 == 0:
        size += 1
    center = size // 2
    kernel = np.zeros((size, size), dtype=np.float32)

    half = (length - 1) / 2.0
    x0 = int(round(center - half))
    x1 = int(round(center + half))
    cv2.line(
        kernel,
        (x0, center),
        (x1, center),
        1.0,
        thickness=1,
        lineType=cv2.LINE_AA,
    )

    rot = cv2.getRotationMatrix2D((center, center), angle_deg, 1.0)
    kernel = cv2.warpAffine(
        kernel,
        rot,
        (size, size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return _crop_and_normalize(kernel)


def _shake_kernel(
    length: int,
    angle_deg: float,
    rng: np.random.Generator,
    jitter_deg: float = 20.0,
):
    """由 3~4 段短折线组成的轻微抖动核（本轮 YAML 不启用）。"""
    length = max(3, int(length))
    size = int(np.ceil(length * 1.5)) + 5
    if size % 2 == 0:
        size += 1
    center = size // 2
    kernel = np.zeros((size, size), dtype=np.float32)

    n_steps = int(rng.integers(3, 5))  # 3 或 4 段
    step_len = length / float(n_steps - 1)
    pts = [(float(center), float(center))]
    step_angles = []
    for _ in range(n_steps - 1):
        ang = angle_deg + float(rng.uniform(-jitter_deg, jitter_deg))
        step_angles.append(round(ang % 180.0, 3))
        rad = np.deg2rad(ang)
        x = pts[-1][0] + step_len * np.cos(rad)
        y = pts[-1][1] + step_len * np.sin(rad)
        pts.append((float(x), float(y)))

    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        cv2.line(
            kernel,
            (int(round(x0)), int(round(y0))),
            (int(round(x1)), int(round(y1))),
            1.0,
            thickness=1,
            lineType=cv2.LINE_AA,
        )

    # 轻微软化，让折线轨迹更接近真实抖动，而不是硬折线
    kernel = cv2.GaussianBlur(kernel, (3, 3), 0.6)
    cropped = _crop_and_normalize(kernel)
    return cropped, n_steps, step_angles, jitter_deg


def apply(image: np.ndarray, params: dict, rng: np.random.Generator):
    """对 RGB uint8 图像做一次轻微运动模糊。"""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"motion_blur 需要 HxWx3 的 RGB 图像，实际形状: {image.shape}")
    if image.dtype != np.uint8:
        raise ValueError(f"motion_blur 需要 uint8 图像，实际 dtype: {image.dtype}")

    h, w = image.shape[:2]
    source_long_side = max(h, w)
    reference_long_side = int(params.get("reference_long_side", 640))
    if reference_long_side <= 0:
        raise ValueError(
            f"reference_long_side 必须为正整数，实际为: {reference_long_side}"
        )

    mode = _sample_mode(params, rng)
    if "kernel_length_ref" not in params:
        raise ValueError(
            "motion_blur 需要 kernel_length_ref（参考分辨率下的模糊长度）"
        )
    kernel_length_ref = _sample_range(
        rng, params["kernel_length_ref"], "kernel_length_ref"
    )
    if kernel_length_ref <= 0:
        raise ValueError(f"kernel_length_ref 必须为正数: {kernel_length_ref}")

    # 参考分辨率 -> 源图像素
    source_kernel_float = (
        kernel_length_ref * float(source_long_side) / float(reference_long_side)
    )
    source_length = max(3, int(round(source_kernel_float)))
    kernel_length_ref_effective = (
        source_length * float(reference_long_side) / float(source_long_side)
    )

    sampled_angle = _sample_angle(params, rng)
    angle = sampled_angle % 180.0

    if mode == "linear":
        kernel = _linear_kernel(source_length, angle)
        shake_info = {}
    else:
        jitter_deg = float(params.get("shake_jitter_deg", 20.0))
        kernel, n_steps, step_angles, jitter_deg = _shake_kernel(
            source_length, angle, rng, jitter_deg
        )
        shake_info = {
            "shake_steps": int(n_steps),
            "shake_step_angles": step_angles,
            "shake_jitter_deg": float(jitter_deg),
        }

    border_mode = str(params.get("border_mode", "reflect")).lower()
    if border_mode not in _BORDER_MODES:
        raise ValueError(
            f"不支持的 border_mode: {border_mode!r}，可选 {sorted(_BORDER_MODES)}"
        )

    out = cv2.filter2D(
        image,
        ddepth=-1,
        kernel=kernel,
        borderType=_BORDER_MODES[border_mode],
    )
    if out.shape != image.shape:
        raise RuntimeError(
            f"motion_blur 输出尺寸异常: {out.shape} != {image.shape}"
        )
    if out.dtype != np.uint8:
        out = np.clip(out, 0, 255).astype(np.uint8)

    applied = {
        "method": "motion_blur",
        "blur_type": "motion_blur",
        "mode": mode,
        # 参考分辨率下的模糊长度（采样值）
        "kernel_length_ref": round(float(kernel_length_ref), 4),
        # 源图上的实际卷积核长度（整数像素）
        "kernel_length": int(source_length),
        # 由参考长度换算出的源图像素浮点值，便于审计
        "source_kernel_length_float": round(float(source_kernel_float), 4),
        # 实际整数核反算回参考分辨率的等效长度
        "kernel_length_ref_effective": round(
            float(kernel_length_ref_effective), 4
        ),
        "reference_long_side": int(reference_long_side),
        "source_long_side": int(source_long_side),
        "angle": round(float(angle), 3),
        "sampled_angle": round(float(sampled_angle), 3),
        "kernel_size": [int(kernel.shape[0]), int(kernel.shape[1])],
        "kernel_sum": round(float(kernel.sum()), 6),
        "border_mode": border_mode,
        "input_size": [int(w), int(h)],
        "output_size": [int(w), int(h)],
    }
    applied.update(shake_info)
    return out, applied
