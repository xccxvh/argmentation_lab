"""Low-light, motion blur and sensor noise joint preview."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.image_loader import load_image

IMAGE_PATH = r"F:\葡萄图片\11\trigger_000003_camera0_frame592_rgb.bmp"
OUTPUT_PATH = (
    Path(__file__).resolve().parent
    / "results"
    / "lowlight_v1"
    / "comparison.png"
)

# (name, light gain, actual 960-px kernel length, read noise r, signal noise s)
LEVELS = [
    ("Weak", 0.80, 5, 4, 6),
    ("Medium", 0.60, 9, 10, 14),
    ("Strong", 0.40, 15, 16, 22),
]

PREVIEW_WIDTH = 960
PREVIEW_HEIGHT = 640
NOISE_SEED = 42
NOISE_SHARED_FRACTION = 0.85
LABEL_HEIGHT = 32


def add_noise(img: np.ndarray, r: int, s: int, z: np.ndarray) -> np.ndarray:
    y = img @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    h = np.clip((y - 180.0) / 75.0, 0.0, 1.0)
    sigma = np.sqrt(r * r + s * s * y / 128.0) * (1.0 - 0.5 * h)
    return img + sigma[..., None] * z


def u8(img: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def _labeled_tile(image: np.ndarray, label: str) -> Image.Image:
    picture = Image.fromarray(image, mode="RGB")
    tile = Image.new(
        "RGB",
        (PREVIEW_WIDTH, PREVIEW_HEIGHT + LABEL_HEIGHT),
        (255, 255, 255),
    )
    draw = ImageDraw.Draw(tile)
    draw.text((8, 5), label, fill=(0, 0, 0), font=ImageFont.load_default(size=20))
    tile.paste(picture, (0, LABEL_HEIGHT))
    return tile


def _save_grid(rows: list[list[Image.Image]], path: Path) -> None:
    tile_width = rows[0][0].width
    tile_height = rows[0][0].height
    canvas = Image.new(
        "RGB",
        (tile_width * len(rows[0]), tile_height * len(rows)),
        (255, 255, 255),
    )
    for row_index, row in enumerate(rows):
        for column_index, tile in enumerate(row):
            canvas.paste(
                tile,
                (column_index * tile_width, row_index * tile_height),
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, format="PNG", compress_level=3)


def main() -> None:
    rgb = load_image(Path(IMAGE_PATH))
    base = cv2.resize(
        rgb, (PREVIEW_WIDTH, PREVIEW_HEIGHT), interpolation=cv2.INTER_AREA
    )
    x = base.astype(np.float32)
    rng = np.random.default_rng(NOISE_SEED)
    z = (
        np.sqrt(NOISE_SHARED_FRACTION)
        * rng.standard_normal((PREVIEW_HEIGHT, PREVIEW_WIDTH, 1))
        + np.sqrt(1.0 - NOISE_SHARED_FRACTION)
        * rng.standard_normal(x.shape)
    ).astype(np.float32)

    rows = [[base], [base], [base]]
    for name, gain, k, r, s in LEVELS:
        dark = x * gain
        kernel = np.ones((1, k), dtype=np.float32) / k
        blurred = cv2.filter2D(
            dark, -1, kernel, borderType=cv2.BORDER_REFLECT_101
        )
        rows[0].append(u8(add_noise(dark, r, s, z)))
        rows[1].append(u8(blurred))
        rows[2].append(u8(add_noise(blurred, r, s, z)))

    combinations = (
        "Low light + Noise",
        "Low light + Blur",
        "Low light + Blur + Noise",
    )
    grid = []
    for row_index, row_images in enumerate(rows):
        tiles = [
            _labeled_tile(
                row_images[0], f"Original | {combinations[row_index]}"
            )
        ]
        for (name, gain, k, r, s), picture in zip(LEVELS, row_images[1:]):
            if row_index == 0:
                label = f"{name} | Light {gain:.2f} | Noise ({r},{s})"
            elif row_index == 1:
                label = f"{name} | Light {gain:.2f} | Blur {k} px"
            else:
                label = (
                    f"{name} | Light {gain:.2f} | Blur {k} px"
                    f" | Noise ({r},{s})"
                )
            tiles.append(_labeled_tile(picture, label))
        grid.append(tiles)

    _save_grid(grid, OUTPUT_PATH)


if __name__ == "__main__":
    main()
