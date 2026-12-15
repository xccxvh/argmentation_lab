"""Low-light, strong-light and backlight scene previews."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

from src import shadow
from src.image_loader import load_image

SRC_PATH = Path(r"F:\葡萄图片\11\trigger_000003_camera0_frame592_rgb.bmp")
OUT_DIR = (
    Path(__file__).resolve().parent / "results" / "lighting_scenes_v1"
)

PREVIEW_WIDTH = 960
PREVIEW_HEIGHT = 640
NOISE_SEED = 42
NOISE_SHARED_FRACTION = 0.85
SHADOW_SEED = 42
LABEL_HEIGHT = 32

# (label, gain k, gamma, horizontal blur px, noise r, noise s)
LOWLIGHT_SCENES = [
    ("High gain", 0.80, 1.30, 5, 16, 22),
    ("Long exposure", 0.80, 1.30, 15, 4, 6),
    ("Overcast", 0.90, 1.15, 5, 4, 6),
    ("Low light", 0.80, 1.40, 9, 10, 14),
    ("Extreme", 0.70, 1.70, 15, 16, 22),
]

# (label, gain, extra highlight gain)
OVEREXPOSURE_LEVELS = [
    ("Weak", 1.15, 1.20),
    ("Medium", 1.35, 1.50),
    ("Strong", 1.60, 1.80),
]

# (label, S-curve exponent p)
BACKLIGHT_LEVELS = [
    ("Weak", 1.25),
    ("Medium", 1.65),
    ("Strong", 2.20),
]

# (label, gain, shadow strength, warm offset)
SUNNY_SHADOW_LEVELS = [
    ("Weak", 1.15, 0.20, 0.10),
    ("Medium", 1.30, 0.40, 0.20),
    ("Strong", 1.50, 0.60, 0.30),
]


def u8(a: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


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
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    base = cv2.resize(
        load_image(SRC_PATH),
        (PREVIEW_WIDTH, PREVIEW_HEIGHT),
        interpolation=cv2.INTER_AREA,
    )
    x = base.astype(np.float32)
    w = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    L = (x @ w) / 255.0

    rng = np.random.default_rng(NOISE_SEED)
    z = (
        np.sqrt(NOISE_SHARED_FRACTION)
        * rng.standard_normal((PREVIEW_HEIGHT, PREVIEW_WIDTH, 1))
        + np.sqrt(1.0 - NOISE_SHARED_FRACTION)
        * rng.standard_normal(x.shape)
    ).astype(np.float32)

    def lowlight(k: float, gamma: float, n: int, r: int, s: int) -> np.ndarray:
        dark = x * (k * L ** (gamma - 1.0))[..., None]
        kernel = np.ones((1, n), np.float32) / n
        blurred = cv2.filter2D(
            dark, -1, kernel, borderType=cv2.BORDER_REFLECT_101
        )
        y = blurred @ w
        h = np.clip((y - 180.0) / 75.0, 0.0, 1.0)
        sigma = np.sqrt(r * r + s * s * y / 128.0) * (1.0 - 0.5 * h)
        return u8(blurred + sigma[..., None] * z)

    lowlight_tiles = {"Original": _labeled_tile(base, "Original")}
    for label, k, gamma, n, r, s in LOWLIGHT_SCENES:
        text = (
            f"{label} | k={k:.2f} | Gamma {gamma:.2f}"
            f" | Blur {n} px | Noise ({r},{s})"
        )
        lowlight_tiles[label] = _labeled_tile(
            lowlight(k, gamma, n, r, s), text
        )
    _save_grid(
        [
            [
                lowlight_tiles["Original"],
                lowlight_tiles["High gain"],
                lowlight_tiles["Long exposure"],
            ],
            [
                lowlight_tiles["Overcast"],
                lowlight_tiles["Low light"],
                lowlight_tiles["Extreme"],
            ],
        ],
        OUT_DIR / "lowlight.png",
    )

    t = np.clip((L - 0.55) / 0.35, 0.0, 1.0)
    highlight = t * t * (3.0 - 2.0 * t)

    def overexposure(gain: float, extra: float) -> np.ndarray:
        return u8(x * (gain * (1.0 + (extra - 1.0) * highlight))[..., None])

    def backlight(p: float) -> np.ndarray:
        a = L ** p
        target = a / (a + (1.0 - L) ** p)
        return u8(x * (target / np.maximum(L, 1e-6))[..., None])

    cfg_path = Path(__file__).resolve().parent / "config" / "augmentation.yaml"
    params = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["shadow"]
    params["shadow_mask_seed"] = SHADOW_SEED
    mask, _ = shadow._make_mask(base.shape[:2], params)
    h = np.clip((L * 255.0 - 180.0) / 75.0, 0.0, 1.0)

    def sunny_shadow(
        gain: float, strength: float, warm: float
    ) -> np.ndarray:
        lit = x * (gain * (1.0 - strength * mask))[..., None]
        tint = lit * np.exp(
            np.array([warm, 0.0, -warm], dtype=np.float32)
        )
        tint *= ((lit @ w) / np.maximum(tint @ w, 1e-6))[..., None]
        return u8(lit + (1.0 - 0.8 * h)[..., None] * (tint - lit))

    overexposure_row = [
        _labeled_tile(base, "Original | Overexposure")
    ]
    for name, gain, extra in OVEREXPOSURE_LEVELS:
        overexposure_row.append(
            _labeled_tile(
                overexposure(gain, extra),
                f"{name} | Gain {gain:.2f} | Extra {extra:.2f}",
            )
        )

    backlight_row = [_labeled_tile(base, "Original | Backlight")]
    for name, p in BACKLIGHT_LEVELS:
        backlight_row.append(
            _labeled_tile(backlight(p), f"{name} | p={p:.2f}")
        )

    sunny_row = [
        _labeled_tile(base, "Original | Sun + Shadow + Warm")
    ]
    for name, gain, strength, warm in SUNNY_SHADOW_LEVELS:
        sunny_row.append(
            _labeled_tile(
                sunny_shadow(gain, strength, warm),
                f"{name} | Gain {gain:.2f} | Shadow {strength:.2f}"
                f" | Warm {warm:.2f}",
            )
        )

    _save_grid(
        [overexposure_row, backlight_row, sunny_row],
        OUT_DIR / "sunlight.png",
    )


if __name__ == "__main__":
    main()
