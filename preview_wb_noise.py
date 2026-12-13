"""Single-image preview for white balance and sensor noise.

Usage:
    python preview_wb_noise.py "path/to/image.bmp"
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.image_loader import load_image

# ---- preview parameters -------------------------------------------------
PREVIEW_LONG_SIDE = 960
WB_STEPS = [0.15, 0.32, 0.42]
NOISE_LEVELS = [(4, 6), (10, 14), (16, 22)]
NOISE_NAMES = ("Weak", "Medium", "Strong")
NOISE_SEED = 42
NOISE_SHARED_FRACTION = 0.85
LABEL_HEIGHT = 30
ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "results" / "wb_noise_v2"


def _highlight_weight(x: np.ndarray) -> np.ndarray:
    w = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    luminance = x @ w
    return np.clip((luminance - 180.0) / 75.0, 0.0, 1.0)


def white_balance(x: np.ndarray, t: float, h: np.ndarray) -> np.ndarray:
    """Warm/cool RGB gain with luminance restoration and highlight attenuation."""
    w = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    y = x * np.exp(np.array([t, 0.0, -t], dtype=np.float32))
    y *= ((x @ w) / np.maximum(y @ w, 1e-6))[..., None]
    wb = x + (1.0 - 0.80 * h[..., None]) * (np.clip(y, 0, 255) - x)
    return np.clip(np.rint(wb), 0, 255).astype(np.uint8)


def sensor_noise(
    x: np.ndarray,
    level: tuple[int, int],
    z: np.ndarray,
    h: np.ndarray,
) -> np.ndarray:
    """RGB read + signal-dependent noise with highlight attenuation."""
    r, s = level
    w = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    y = x @ w
    sigma = np.sqrt(r * r + s * s * y / 128.0)
    sigma *= 1.0 - 0.50 * h
    return np.clip(np.rint(x + sigma[..., None] * z), 0, 255).astype(np.uint8)


def _resize_long_side(image: np.ndarray, long_side: int) -> Image.Image:
    height, width = image.shape[:2]
    if width >= height:
        size = (long_side, max(1, round(height * long_side / width)))
    else:
        size = (max(1, round(width * long_side / height)), long_side)
    return Image.fromarray(image, mode="RGB").resize(size, Image.LANCZOS)


def _labeled_tile(image: np.ndarray, label: str) -> Image.Image:
    picture = Image.fromarray(image, mode="RGB")
    band = Image.new("RGB", (picture.width, LABEL_HEIGHT), (245, 245, 245))
    draw = ImageDraw.Draw(band)
    draw.text((8, 5), label, fill=(0, 0, 0), font=ImageFont.load_default(size=20))
    tile = Image.new(
        "RGB", (picture.width, picture.height + LABEL_HEIGHT), (245, 245, 245)
    )
    tile.paste(band, (0, 0))
    tile.paste(picture, (0, LABEL_HEIGHT))
    return tile


def _save_grid(rows: list[list[Image.Image]], path: Path) -> None:
    width = rows[0][0].width
    height = rows[0][0].height
    canvas = Image.new(
        "RGB", (width * len(rows[0]), height * len(rows)), (255, 255, 255)
    )
    for row_index, row in enumerate(rows):
        for column_index, tile in enumerate(row):
            canvas.paste(tile, (column_index * width, row_index * height))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, format="PNG", compress_level=3)


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit('usage: python preview_wb_noise.py "path/to/image.bmp"')

    image = load_image(Path(sys.argv[1]))
    preview = _resize_long_side(image, PREVIEW_LONG_SIDE)
    x = np.asarray(preview, dtype=np.float32)
    h = _highlight_weight(x)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    original_tile = _labeled_tile(np.asarray(preview, dtype=np.uint8), "Original")

    warm_row = [original_tile]
    cool_row = [original_tile]
    for step in WB_STEPS:
        warm_row.append(
            _labeled_tile(white_balance(x, step, h), f"Warm {step:+.2f}")
        )
        cool_row.append(
            _labeled_tile(white_balance(x, -step, h), f"Cool {-step:+.2f}")
        )
    _save_grid([warm_row, cool_row], OUTPUT_DIR / "white_balance.png")

    rng = np.random.default_rng(NOISE_SEED)
    shared = np.sqrt(NOISE_SHARED_FRACTION) * rng.standard_normal(
        (x.shape[0], x.shape[1], 1)
    )
    independent = np.sqrt(1.0 - NOISE_SHARED_FRACTION) * rng.standard_normal(
        x.shape
    )
    z = (shared + independent).astype(np.float32)

    noise_tiles = {
        name: _labeled_tile(
            sensor_noise(x, level, z, h),
            f"{name} (r={level[0]}, s={level[1]})",
        )
        for name, level in zip(NOISE_NAMES, NOISE_LEVELS)
    }
    _save_grid(
        [
            [original_tile, noise_tiles["Weak"]],
            [noise_tiles["Medium"], noise_tiles["Strong"]],
        ],
        OUTPUT_DIR / "sensor_noise.png",
    )


if __name__ == "__main__":
    main()
