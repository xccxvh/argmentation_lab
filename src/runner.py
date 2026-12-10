"""统一运行入口（第一阶段收缩版）。

只包含两个模块：
    distance      距离 / 尺度泛化
    motion_blur   轻微运动模糊泛化

输出
----
<output>/
    originals/                         原图（解码后的 RGB 参考图）
    distance/                          距离泛化结果
    motion_blur/                       运动模糊结果
    augmentation_records.csv           每张增强图的参数与质量记录
    run_metadata.json                  本次运行配置与软件版本

原始图片只读，不会被覆盖。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

from . import distance, motion_blur
from .image_loader import list_images, load_image

MODULES = {
    "distance": distance,
    "motion_blur": motion_blur,
}
MODULE_ORDER = {"distance": 0, "motion_blur": 1}
BASE_LEVELS = ["weak", "medium", "strong"]
MOTION_LEVELS = ["weak", "medium", "strong", "extreme"]
LEVELS = MOTION_LEVELS
LEVEL_ORDER = {name: i for i, name in enumerate(MOTION_LEVELS)}

FIELDNAMES = [
    "original_path",
    "original_name",
    "original_relpath",
    "width",
    "height",
    "module",
    "method",
    "level",
    "mode",
    "padding_mode",
    "seed",
    "subseed",
    "params_json",
    "output_path",
    "output_width",
    "output_height",
    "quality_status",
    "quality_issues",
    "mean_luma",
    "overexposed_ratio",
    "underexposed_ratio",
    "black_border_ratio",
    "scale_factor",
    "offset_x",
    "offset_y",
    "blur_type",
    "kernel_length",
    "angle",
    "sampled_angle",
    "kernel_size",
    # 第一阶段优化新增字段（原有字段含义保持不变）
    "content_area_ratio",
    "padding_area_ratio",
    "padding_blur_sigma",
    "feather_sigma",
    "source_long_side",
    "reference_long_side",
    "kernel_length_ref",
    "kernel_length_ref_effective",
    "laplacian_variance_ratio",
    # 第二轮新增字段
    "center_x",
    "center_y",
    "center_scale",
    "transition_ratio",
    "mapping_monotonic",
    "boundary_max_error_px",
    "out_of_bounds_pixels",
    "kernel_center_offset_px",
    "kernel_centroid_to_anchor_px",
    "direction_seed",
]


def stable_subseed(seed: int, relpath: str, module: str, level: str) -> int:
    """由全局 seed + 相对路径 + 模块 + 等级生成稳定的子随机种子。

    使用 blake2b，不使用 Python 内置 hash()（后者跨进程不稳定）。
    """
    digest = hashlib.blake2b(digest_size=8)
    for part in (seed, relpath, module, level):
        digest.update(str(part).encode("utf-8"))
        digest.update(b"\x00")
    return int.from_bytes(digest.digest(), "little") % (2**63 - 1)


def _safe_stem(relpath: Path) -> str:
    base = relpath.with_suffix("").as_posix().replace("/", "__")
    # 保留中文等 Unicode 字符，只替换 Windows 文件名非法字符
    base = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", base).strip(" .")
    return base or "image"


def _assign_stems(images: list[Path], input_root: Path) -> dict[Path, str]:
    stems: dict[Path, str] = {}
    used: set[str] = set()
    for path in images:
        try:
            rel = path.relative_to(input_root)
        except ValueError:
            rel = Path(path.name)
        base = _safe_stem(rel)
        candidate = base
        if candidate in used:
            suffix = hashlib.blake2b(
                rel.as_posix().encode("utf-8"), digest_size=3
            ).hexdigest()
            candidate = f"{base}__{suffix}"
        used.add(candidate)
        stems[path] = candidate
    return stems


def _build_params(config: dict, module: str, level: str) -> dict:
    module_cfg = config.get(module, {})
    levels = module_cfg.get("levels", {})
    if level not in levels:
        raise ValueError(f"模块 {module} 没有等级 {level}")
    params = dict(levels[level])
    if module == "distance":
        params.setdefault("method", module_cfg.get("method", "scale_pad"))
        params.setdefault(
            "nonlinear", module_cfg.get("nonlinear", {})
        )
        params.setdefault("interpolation", module_cfg.get("interpolation", "area"))
        params.setdefault(
            "padding_blur_sigma_ratio",
            module_cfg.get("padding_blur_sigma_ratio", 0.006),
        )
        params.setdefault(
            "feather_sigma_ratio",
            module_cfg.get("feather_sigma_ratio", 0.0025),
        )
    elif module == "motion_blur":
        params.setdefault("border_mode", module_cfg.get("border_mode", "reflect"))
        params.setdefault(
            "reference_long_side",
            module_cfg.get("reference_long_side", 640),
        )
        params.setdefault(
            "direction_range",
            module_cfg.get("direction_range", [0, 180]),
        )
        params.setdefault(
            "shake_jitter_deg", module_cfg.get("shake_jitter_deg", 20)
        )
    return params


def _save_png(image: np.ndarray, path: Path) -> None:
    """用 Pillow 保存 PNG，兼容含中文/空格等字符的 Windows 路径。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        Image.fromarray(image, mode="RGB").save(
            path, format="PNG", compress_level=3
        )
    except Exception as exc:
        raise OSError(f"图片写入失败: {path} ({exc})") from exc


def _check_output(
    original: np.ndarray, output: np.ndarray, quality_cfg: dict
) -> tuple[str, str, dict]:
    """只做异常发现，不删除、不拒绝任何结果。"""
    issues: list[str] = []

    if output.shape != original.shape:
        issues.append(f"size_changed:{output.shape}!={original.shape}")
    if output.ndim != 3 or output.shape[2] != 3:
        issues.append(f"not_rgb:{output.shape}")
    if output.dtype != np.uint8:
        issues.append(f"dtype:{output.dtype}")
    try:
        if not bool(np.isfinite(output).all()):
            issues.append("nan_or_inf")
    except TypeError:
        pass

    max_over = float(quality_cfg.get("max_overexposed_ratio", 0.50))
    max_under = float(quality_cfg.get("max_underexposed_ratio", 0.45))
    max_border = float(quality_cfg.get("max_black_border_ratio", 0.50))
    border_fraction = float(quality_cfg.get("border_fraction", 0.02))

    mean_luma = over = under = black_border = 0.0
    if output.ndim == 3 and output.shape[2] == 3:
        # 用 OpenCV 转灰度，避免大图上的额外 float 内存
        gray = cv2.cvtColor(output, cv2.COLOR_RGB2GRAY)
        mean_luma = float(gray.mean())
        over = float(np.mean(gray >= 250))
        under = float(np.mean(gray <= 5))

        if over > max_over:
            issues.append(f"overexposed:{over:.3f}")
        if under > max_under:
            issues.append(f"underexposed:{under:.3f}")

        h, w = output.shape[:2]
        bh = max(1, int(round(h * border_fraction)))
        bw = max(1, int(round(w * border_fraction)))
        channel_max = output.max(axis=2)
        strips = [
            channel_max[:bh, :],
            channel_max[h - bh :, :],
            channel_max[:, :bw],
            channel_max[:, w - bw :],
        ]
        dark = sum(int(np.count_nonzero(strip <= 3)) for strip in strips)
        total = sum(int(strip.size) for strip in strips)
        black_border = float(dark / total) if total else 0.0
        if black_border > max_border:
            issues.append(f"black_border:{black_border:.3f}")

    stats = {
        "mean_luma": round(mean_luma, 3),
        "overexposed_ratio": round(over, 6),
        "underexposed_ratio": round(under, 6),
        "black_border_ratio": round(black_border, 6),
    }
    status = "ok" if not issues else "warning"
    return status, ";".join(issues), stats


def _laplacian_variance(image: np.ndarray) -> float:
    """灰度 Laplacian 方差，用于衡量运动模糊前后的清晰度变化。"""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _apply_extra_quality_checks(
    status: str,
    issues: str,
    applied: dict,
    quality_cfg: dict,
) -> tuple[str, str]:
    """根据实际增强参数追加参数级 warning（不删除图像）。"""
    max_padding = float(quality_cfg.get("max_padding_area_ratio", 0.20))
    padding = applied.get("padding_area_ratio")
    if padding is not None:
        try:
            padding = float(padding)
        except (TypeError, ValueError):
            padding = None
    if padding is not None and padding > max_padding:
        message = f"padding_area:{padding:.3f}"
        issues = f"{issues};{message}" if issues else message
        status = "warning"
    return status, issues


def _row_from_result(
    *,
    path: Path,
    relpath: Path,
    image: np.ndarray,
    module_name: str,
    level: str,
    seed: int,
    subseed: int,
    out: np.ndarray,
    out_path: Path,
    applied: dict,
    status: str,
    issues: str,
    stats: dict,
) -> dict:
    return {
        "original_path": str(path.resolve()),
        "original_name": path.name,
        "original_relpath": relpath.as_posix(),
        "width": int(image.shape[1]),
        "height": int(image.shape[0]),
        "module": module_name,
        "method": str(applied.get("method", module_name)),
        "level": level,
        "mode": str(applied.get("mode", "")),
        "padding_mode": str(applied.get("padding_mode", "")),
        "seed": int(seed),
        "subseed": int(subseed),
        "params_json": json.dumps(applied, ensure_ascii=False, sort_keys=True),
        "output_path": str(out_path.resolve()),
        "output_width": int(out.shape[1]),
        "output_height": int(out.shape[0]),
        "quality_status": status,
        "quality_issues": issues,
        "mean_luma": stats["mean_luma"],
        "overexposed_ratio": stats["overexposed_ratio"],
        "underexposed_ratio": stats["underexposed_ratio"],
        "black_border_ratio": stats["black_border_ratio"],
        "scale_factor": applied.get("scale_factor", ""),
        "offset_x": applied.get("offset_x", ""),
        "offset_y": applied.get("offset_y", ""),
        "blur_type": applied.get("blur_type", ""),
        "kernel_length": applied.get("kernel_length", ""),
        "angle": applied.get("angle", ""),
        "sampled_angle": applied.get("sampled_angle", ""),
        "kernel_size": (
            json.dumps(applied["kernel_size"])
            if "kernel_size" in applied
            else ""
        ),
        "content_area_ratio": applied.get("content_area_ratio", ""),
        "padding_area_ratio": applied.get("padding_area_ratio", ""),
        "padding_blur_sigma": applied.get("padding_blur_sigma", ""),
        "feather_sigma": applied.get("feather_sigma", ""),
        "source_long_side": applied.get("source_long_side", ""),
        "reference_long_side": applied.get("reference_long_side", ""),
        "kernel_length_ref": applied.get("kernel_length_ref", ""),
        "kernel_length_ref_effective": applied.get(
            "kernel_length_ref_effective", ""
        ),
        "laplacian_variance_ratio": applied.get(
            "laplacian_variance_ratio", ""
        ),
        "center_x": (
            applied["center"][0]
            if isinstance(applied.get("center"), (list, tuple))
            and len(applied["center"]) == 2
            else ""
        ),
        "center_y": (
            applied["center"][1]
            if isinstance(applied.get("center"), (list, tuple))
            and len(applied["center"]) == 2
            else ""
        ),
        "center_scale": applied.get("center_scale", ""),
        "transition_ratio": applied.get("transition_ratio", ""),
        "mapping_monotonic": applied.get("mapping_monotonic", ""),
        "boundary_max_error_px": applied.get("boundary_max_error_px", ""),
        "out_of_bounds_pixels": applied.get("out_of_bounds_pixels", ""),
        "kernel_center_offset_px": applied.get(
            "kernel_center_offset_px", ""
        ),
        "kernel_centroid_to_anchor_px": applied.get(
            "kernel_centroid_to_anchor_px", ""
        ),
        "direction_seed": (
            applied.get("direction_seed")
            if applied.get("direction_seed") is not None
            else ""
        ),
    }


def _merge_records(csv_path: Path, new_rows: list[dict]) -> None:
    """按 (图片, 模块, 等级) 合并记录，重复运行不会产生重复行。"""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[tuple[str, str, str], dict] = {}
    if csv_path.exists():
        with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                key = (
                    row.get("original_relpath", ""),
                    row.get("module", ""),
                    row.get("level", ""),
                )
                existing[key] = row
    for row in new_rows:
        key = (row["original_relpath"], row["module"], row["level"])
        existing[key] = row

    ordered = sorted(
        existing.values(),
        key=lambda row: (
            row.get("original_relpath", ""),
            MODULE_ORDER.get(row.get("module", ""), 99),
            LEVEL_ORDER.get(row.get("level", ""), 99),
        ),
    )
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        for row in ordered:
            writer.writerow({key: row.get(key, "") for key in FIELDNAMES})


def _software_versions() -> dict:
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "pyyaml": yaml.__version__,
    }
    try:
        import PIL

        versions["pillow"] = PIL.__version__
    except Exception:
        pass
    try:
        import rawpy

        versions["rawpy"] = rawpy.__version__
    except Exception:
        pass
    return versions


def _write_metadata(
    output_root: Path,
    *,
    input_path: Path,
    config_path: Path,
    config: dict,
    modules: list[str],
    level: str,
    seed: int,
    limit: int,
    image_count: int,
    processed: int,
    failures: int,
) -> None:
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input": str(input_path.resolve()),
        "output": str(output_root.resolve()),
        "config_file": str(config_path.resolve()),
        "modules": modules,
        "level": level,
        "seed": seed,
        "limit": limit,
        "image_count": image_count,
        "outputs_written": processed,
        "failures": failures,
        "config": config,
        "software_versions": _software_versions(),
    }
    with (output_root / "run_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)


def _load_config(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在: {path}")
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"配置文件内容不是字典: {path}")
    for module in ("distance", "motion_blur"):
        if module not in config:
            raise ValueError(f"配置文件缺少模块: {module}")
    return config


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="葡萄绿果期图像泛化：距离 / 运动模糊（第一阶段收缩版）"
    )
    parser.add_argument("--input", required=True, help="输入图片或图片目录")
    parser.add_argument("--output", required=True, help="输出目录")
    parser.add_argument(
        "--module",
        choices=["distance", "motion_blur", "all"],
        default="all",
        help="要运行的模块；all 表示当前两个模块，不代表之前七类",
    )
    parser.add_argument(
        "--level",
        choices=LEVELS,
        default="weak",
        help="增强等级，默认 weak；extreme 仅 motion_blur 支持",
    )
    parser.add_argument("--seed", type=int, default=None, help="覆盖 YAML 中的全局种子")
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="最多处理图片数，默认 10；0 表示不限制（不建议对全量数据集使用）",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="YAML 配置路径，默认 config/augmentation.yaml",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    project_root = Path(__file__).resolve().parents[1]
    config_path = (
        Path(args.config) if args.config else project_root / "config" / "augmentation.yaml"
    )
    try:
        config = _load_config(config_path)
    except Exception as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1

    seed = int(args.seed if args.seed is not None else config.get("seed", 0))
    requested = ["distance", "motion_blur"] if args.module == "all" else [args.module]
    modules = []
    unsupported_levels = []
    for name in requested:
        if not bool(config.get(name, {}).get("enabled", True)):
            continue
        if args.level not in config.get(name, {}).get("levels", {}):
            unsupported_levels.append(name)
            continue
        modules.append(name)
    if not modules:
        print(
            f"[error] 没有模块支持等级 {args.level}: {requested}",
            file=sys.stderr,
        )
        return 1
    if unsupported_levels:
        print(
            f"[info] 等级 {args.level} 不适用于 {unsupported_levels}，已跳过",
            file=sys.stderr,
        )
    for name in modules:
        _build_params(config, name, args.level)  # 提前校验等级配置

    input_path = Path(args.input)
    output_root = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)

    try:
        images = list_images(input_path, exclude_dir=output_root)
    except Exception as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1

    if args.limit and args.limit > 0:
        images = images[: args.limit]
    if not images:
        print(f"[error] 输入路径下没有支持的图片: {input_path}", file=sys.stderr)
        return 1

    input_root = input_path if input_path.is_dir() else input_path.parent
    stems = _assign_stems(images, input_root)
    quality_cfg = config.get("quality", {}) or {}

    rows: list[dict] = []
    failures = 0
    total_outputs = 0

    for index, path in enumerate(images, start=1):
        relpath = path.relative_to(input_root)
        try:
            image = load_image(path)
        except Exception as exc:
            print(f"[{index}/{len(images)}] [error] 读取失败 {path}: {exc}", file=sys.stderr)
            failures += 1
            continue

        stem = stems[path]
        original_out = output_root / "originals" / f"{stem}__original.png"
        try:
            _save_png(image, original_out)
        except Exception as exc:
            print(f"[{index}/{len(images)}] [error] 原图保存失败 {original_out}: {exc}", file=sys.stderr)
            failures += 1
            continue

        print(
            f"[{index}/{len(images)}] {relpath.as_posix()} "
            f"({image.shape[1]}x{image.shape[0]})"
        )

        for module_name in modules:
            module = MODULES[module_name]
            params = _build_params(config, module_name, args.level)
            subseed = stable_subseed(
                seed, relpath.as_posix(), module_name, args.level
            )
            rng = np.random.default_rng(subseed)
            if module_name == "motion_blur":
                # 方向只由图片路径决定，不包含等级：同图四等级方向一致
                params["direction_seed"] = stable_subseed(
                    seed, relpath.as_posix(), "motion_blur", "direction"
                )

            try:
                out, applied = module.apply(image, params, rng)
            except Exception as exc:
                print(f"  [error] {module_name}: {exc}", file=sys.stderr)
                failures += 1
                continue

            # 运动模糊：记录模糊前后的 Laplacian 方差比
            if module_name == "motion_blur":
                lap_before = _laplacian_variance(image)
                lap_after = _laplacian_variance(out)
                applied["laplacian_variance_before"] = round(lap_before, 6)
                applied["laplacian_variance_after"] = round(lap_after, 6)
                if lap_before > 1e-12:
                    applied["laplacian_variance_ratio"] = round(
                        float(lap_after / lap_before), 6
                    )

            status, issues, stats = _check_output(image, out, quality_cfg)
            status, issues = _apply_extra_quality_checks(
                status, issues, applied, quality_cfg
            )
            out_path = (
                output_root
                / module_name
                / f"{stem}__{module_name}__{args.level}.png"
            )
            try:
                _save_png(out, out_path)
            except Exception as exc:
                print(f"  [error] 写入失败 {out_path}: {exc}", file=sys.stderr)
                failures += 1
                continue

            applied = dict(applied)
            applied.update(
                {
                    "module": module_name,
                    "level": args.level,
                    "seed": int(seed),
                    "subseed": int(subseed),
                    "config_file": str(config_path),
                }
            )
            rows.append(
                _row_from_result(
                    path=path,
                    relpath=relpath,
                    image=image,
                    module_name=module_name,
                    level=args.level,
                    seed=seed,
                    subseed=subseed,
                    out=out,
                    out_path=out_path,
                    applied=applied,
                    status=status,
                    issues=issues,
                    stats=stats,
                )
            )
            total_outputs += 1
            suffix = f"  [warning] {issues}" if issues else ""
            print(
                f"  {module_name}: {out_path.name} "
                f"seed={subseed} {status}{suffix}"
            )

    csv_path = output_root / "augmentation_records.csv"
    _merge_records(csv_path, rows)
    _write_metadata(
        output_root,
        input_path=input_path,
        config_path=config_path,
        config=config,
        modules=modules,
        level=args.level,
        seed=seed,
        limit=args.limit,
        image_count=len(images),
        processed=total_outputs,
        failures=failures,
    )

    print(
        f"\n完成: {len(images)} 张输入, {total_outputs} 张增强输出, "
        f"{failures} 个失败"
    )
    print(f"参数记录: {csv_path}")
    print(f"原图参考: {output_root / 'originals'}")
    if failures:
        print(f"[warn] 有 {failures} 个失败项，请查看上方错误信息", file=sys.stderr)
        return 1
    return 0
