"""尺度泛化（Scale Generalization，模块名 distance）。

说明
----
本模块通过在图像平面上缩小整幅内容，改变果穗在画面中的表观尺度。
它**不是**真实的 3D 距离、透视或相机位姿模拟，也不改变拍摄几何关系；
仅作为一种图像平面上的尺度泛化手段。

处理流程
--------
1. 按 scale_range 缩小整幅图像（cv2.INTER_AREA）；
2. 把缩小后的内容放回与原图同尺寸的画布；
3. 填充方式：
   - blurred_reflect（默认）：先做 BORDER_REFLECT_101 反射，再对填充
     区域做高斯模糊；缩放内容保持清晰；内容与填充交界做羽化；
   - reflect：BORDER_REFLECT_101，不模糊；
   - replicate：边缘拉伸，不模糊；
4. 加入很小范围的平移；
5. 输出尺寸、通道数与 dtype 与原图完全一致。

blurred_reflect 的实现
----------------------
- 先由缩小图生成整幅反射画布；
- 对整幅画布做 GaussianBlur 得到模糊背景；
- 把清晰缩小图贴回内容矩形；
- 用羽化后的 alpha 蒙版混合“清晰内容”和“模糊背景”，
  避免拼接处出现硬边。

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
    # 1) 整幅反射画布（与目标尺寸一致）
    reflected = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_REFLECT_101,
    )

    # 2) 填充区域模糊；内容区域稍后会被清晰内容覆盖
    background = cv2.GaussianBlur(reflected, (0, 0), padding_blur_sigma)

    # 3) 清晰内容画布：内容矩形外先填模糊背景，避免羽化时压暗背景
    sharp = background.copy()
    h, w = sharp.shape[:2]
    new_h = h - top - bottom
    new_w = w - left - right
    sharp[top : top + new_h, left : left + new_w] = resized

    # 4) 羽化蒙版：内容矩形内为 1，外为 0，高斯模糊后形成过渡带
    alpha = np.zeros((h, w), dtype=np.float32)
    alpha[top : top + new_h, left : left + new_w] = 1.0
    alpha = cv2.GaussianBlur(alpha, (0, 0), feather_sigma)

    # 5) alpha 混合：内容内部 alpha≈1 保持清晰；外部 alpha≈0 保留模糊背景
    a = alpha[..., None]
    out = (
        background.astype(np.float32) * (1.0 - a)
        + sharp.astype(np.float32) * a
    )
    return np.clip(out + 0.5, 0.0, 255.0).astype(np.uint8)


def apply(image: np.ndarray, params: dict, rng: np.random.Generator):
    """对整幅图像做尺度缩放、填充与轻微平移。"""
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

    # 防御性检查：尺寸必须还原
    if out.shape[:2] != (h, w):
        raise RuntimeError(f"distance 输出尺寸异常: {out.shape[:2]} != {(h, w)}")
    if out.dtype != np.uint8:
        out = np.clip(out, 0, 255).astype(np.uint8)

    centered_left = (w - new_w) / 2.0
    centered_top = (h - new_h) / 2.0
    offset_x = left - centered_left
    offset_y = top - centered_top

    applied = {
        "method": "scale_generalization",
        # 实际执行后的缩放（考虑取整）
        "scale_factor": round(new_w / w, 6),
        "scale_factor_y": round(new_h / h, 6),
        "requested_scale": round(scale, 6),
        "content_size": [int(new_w), int(new_h)],
        # 内容与填充的面积占比（几何面积，不含羽化过渡带）
        "content_area_ratio": round(content_area_ratio, 6),
        "padding_area_ratio": round(padding_area_ratio, 6),
        # 实际平移量（像素），相对于居中位置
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
