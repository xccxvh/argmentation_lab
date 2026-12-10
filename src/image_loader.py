"""图片读取工具。

支持格式
--------
PNG / JPEG / WEBP / BMP / TIFF，以及相机 RAW 文件 DNG。
- 普通图片用 Pillow 读取，并处理 EXIF 方向；
- DNG 用 rawpy 解码为 sRGB 8-bit RGB（本阶段测试图片中包含一张 DNG）。

所有图片统一返回 HxWx3、uint8、RGB 的 numpy 数组。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

SUPPORTED_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".bmp",
    ".tif",
    ".tiff",
    ".dng",
}


def list_images(input_path: str | Path, exclude_dir: str | Path | None = None) -> list[Path]:
    """返回输入文件或目录下的所有支持图片，按路径排序。

    exclude_dir 用于避免把本次输出目录（若位于输入目录内）当成输入。
    """
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"输入路径不存在: {path}")

    if path.is_file():
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"不支持的图片格式: {path.suffix}，"
                f"支持 {sorted(SUPPORTED_EXTENSIONS)}"
            )
        return [path]

    if not path.is_dir():
        raise ValueError(f"输入路径既不是文件也不是目录: {path}")

    exclude = None
    if exclude_dir is not None:
        try:
            exclude = Path(exclude_dir).resolve()
        except OSError:
            exclude = None

    images: list[Path] = []
    for candidate in path.rglob("*"):
        if not candidate.is_file():
            continue
        if candidate.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        if exclude is not None:
            try:
                candidate.resolve().relative_to(exclude)
                continue  # 在输出目录内，跳过
            except ValueError:
                pass
        images.append(candidate)

    images.sort(key=lambda p: str(p).lower())
    return images


def _load_with_pillow(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)

        has_alpha = im.mode in ("RGBA", "LA") or (
            im.mode == "P" and "transparency" in im.info
        )
        if has_alpha:
            rgba = im.convert("RGBA")
            background = Image.new("RGB", rgba.size, (255, 255, 255))
            background.paste(rgba, mask=rgba.getchannel("A"))
            rgb = background
        else:
            rgb = im.convert("RGB")

        array = np.asarray(rgb, dtype=np.uint8)

    return _validate(array, path)


def _load_dng(path: Path) -> np.ndarray:
    try:
        import rawpy
    except ImportError as exc:  # pragma: no cover - 依赖缺失时给出明确提示
        raise RuntimeError(
            "读取 DNG 需要 rawpy。请执行: pip install rawpy"
        ) from exc

    try:
        # 传文件对象而不是路径，避免 Windows 下中文路径在 C 库中出问题
        with path.open("rb") as handle:
            with rawpy.imread(handle) as raw:
                array = raw.postprocess(
                    use_camera_wb=True,
                    no_auto_bright=False,
                    output_bps=8,
                    output_color=rawpy.ColorSpace.sRGB,
                )
    except Exception as exc:
        raise RuntimeError(f"DNG 解码失败: {path} ({exc})") from exc

    return _validate(np.asarray(array, dtype=np.uint8), path)


def _validate(array: np.ndarray, path: Path) -> np.ndarray:
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"图片不是 RGB 三通道: {path}, shape={array.shape}")
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(array)


def load_image(path: str | Path) -> np.ndarray:
    """读取单张图片，返回 RGB uint8 数组。"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"图片不存在: {path}")
    suffix = path.suffix.lower()
    if suffix == ".dng":
        return _load_dng(path)
    if suffix in SUPPORTED_EXTENSIONS:
        return _load_with_pillow(path)
    raise ValueError(
        f"不支持的图片格式: {suffix}，支持 {sorted(SUPPORTED_EXTENSIONS)}"
    )
