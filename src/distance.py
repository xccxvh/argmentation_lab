"""距离 / 尺度泛化（Distance / Scale Generalization）。

目的
----
真实采集时相机距离果穗约 1.5 m，果穗在画面中的占比会小于近距离样片。
在没有果穗检测框的前提下，本模块不单独缩放目标，而是：

1. 将整幅图像按 scale_range 缩小；
2. 用反射填充（BORDER_REFLECT_101）把缩小后的图像放回原尺寸画布，
   避免纯黑/纯白边；
3. 对缩小后的内容加入轻微平移，垂直方向默认略偏上，近似仰视拍摄；
4. 输出尺寸、通道数与 dtype 与原图完全一致。

这样果穗和背景一起变小，背景占比增大，近似模拟“相机离果穗更远”的采集状态。

接口
----
apply(image, params, rng) -> (augmented_image, applied_params)

image : np.ndarray, RGB, uint8
params: 当前等级（weak/medium/strong）的 YAML 配置
rng   : numpy.random.Generator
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


def apply(image: np.ndarray, params: dict, rng: np.random.Generator):
    """对整个图像做缩放 + 反射填充 + 轻微平移。"""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"distance 需要 HxWx3 的 RGB 图像，实际形状: {image.shape}")
    if image.dtype != np.uint8:
        raise ValueError(f"distance 需要 uint8 图像，实际 dtype: {image.dtype}")

    h, w = image.shape[:2]

    scale = _sample_range(rng, params["scale_range"], "scale_range")
    # 本模块只做缩小；保留极小值防止退化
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

    # 相对于“居中放置”的偏移，单位像素
    left = int(round((w - new_w) / 2.0 + shift_x))
    top = int(round((h - new_h) / 2.0 + shift_y))

    # 保证四边 margin 非负，并且拼回后尺寸严格等于原图
    left = min(max(left, 0), w - new_w)
    top = min(max(top, 0), h - new_h)
    right = w - new_w - left
    bottom = h - new_h - top

    padding_mode = str(params.get("padding_mode", "reflect")).lower()
    if padding_mode not in _PADDING_MODES:
        raise ValueError(
            f"不支持的 padding_mode: {padding_mode!r}，"
            f"可选 {sorted(_PADDING_MODES)}（本阶段不使用纯黑/纯白填充）"
        )

    out = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        _PADDING_MODES[padding_mode],
    )

    # 防御性检查：尺寸必须还原
    if out.shape[:2] != (h, w):
        raise RuntimeError(
            f"distance 输出尺寸异常: {out.shape[:2]} != {(h, w)}"
        )
    if out.dtype != np.uint8:
        out = np.clip(out, 0, 255).astype(np.uint8)

    centered_left = (w - new_w) / 2.0
    centered_top = (h - new_h) / 2.0
    offset_x = left - centered_left
    offset_y = top - centered_top

    applied = {
        "method": "distance_scale",
        # 实际执行后的缩放（考虑取整）
        "scale_factor": round(new_w / w, 6),
        "scale_factor_y": round(new_h / h, 6),
        "requested_scale": round(scale, 6),
        "content_size": [int(new_w), int(new_h)],
        # 实际平移量（像素），相对于居中位置
        "offset_x": round(float(offset_x), 3),
        "offset_y": round(float(offset_y), 3),
        "offset_x_ratio": round(float(offset_x / w), 6),
        "offset_y_ratio": round(float(offset_y / h), 6),
        "requested_shift_x_ratio": round(float(shift_x_ratio), 6),
        "requested_shift_y_ratio": round(float(shift_y_ratio), 6),
        "padding_mode": padding_mode,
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
