# 葡萄绿果期图像泛化（第一阶段收缩版）

本阶段只实现两个高优先级方向：

1. **distance**：距离 / 尺度泛化，模拟相机离果穗更远、果穗在画面中占比更小；
2. **motion_blur**：轻微运动模糊，模拟小车行驶和不平整路面造成的动态退化。

光照、色彩、阴影、遮挡、噪声及其他几何变化**本阶段不实现**。代码没有引入
Albumentations，两个模块全部用 OpenCV / NumPy 直接实现；`rawpy` 仅用于读取
测试图片中的 DNG。

---

## 1. 目录结构

```text
augmentation_lab/
├── config/
│   └── augmentation.yaml      # 两个模块的全部参数（weak/medium/strong）
├── src/
│   ├── __init__.py
│   ├── distance.py            # 距离 / 尺度泛化
│   ├── motion_blur.py         # 运动模糊泛化
│   ├── image_loader.py        # 图片读取（PNG/JPEG/WEBP/DNG 等）
│   └── runner.py              # 统一运行、记录、质量检查
├── tests/
│   └── test_augmentation.py   # 基础测试（10 项）
├── input_samples/             # 两张测试照片的副本（原图保持不动）
├── results/
│   └── phase1_two_modules/    # 本阶段样例结果
├── run_lab.py
├── requirements.txt
└── README.md
```

原始图片只读：程序只会把结果写到 `--output` 目录，不会覆盖输入文件。

---

## 2. 环境安装

已在 Python 3.13.9 + Windows 上验证。

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` 固定了已验证的版本：

```text
numpy==2.3.5
opencv-python-headless==4.11.0.86
Pillow==12.0.0
PyYAML==6.0.3
rawpy==0.25.0
```

> 说明：`rawpy` 只用于读取 DNG。如果只处理 PNG/JPEG/WEBP，可以不安装它。

未激活虚拟环境时，可以直接使用 `.venv\Scripts\python run_lab.py ...`。

---

## 3. 运行方式

### 3.1 两个模块一起运行

```bash
python run_lab.py --input 图片目录 --output 输出目录 --module all --level weak
```

当前 `--module all` 只表示 `distance` 和 `motion_blur` 两个模块，不包含之前七类。

### 3.2 单独运行

```bash
python run_lab.py --input 图片目录 --output 输出目录 --module distance --level weak
python run_lab.py --input 图片目录 --output 输出目录 --module motion_blur --level weak
```

### 3.3 参数说明

| 参数 | 说明 |
|---|---|
| `--input` | 单张图片或图片目录（目录会递归查找支持的格式） |
| `--output` | 输出目录，自动创建 |
| `--module` | `distance` / `motion_blur` / `all` |
| `--level` | `weak` / `medium` / `strong`，默认 `weak` |
| `--seed` | 覆盖 YAML 中的全局随机种子 |
| `--limit` | 最多处理图片数，默认 10；`0` 表示不限制 |
| `--config` | YAML 配置路径，默认 `config/augmentation.yaml` |

`--limit` 默认 10，是为了避免误对全量数据集执行增强。本阶段只建议用少量图片测试。

### 3.4 用随附的两张照片生成样例

```bash
python run_lab.py --input input_samples --output results/phase1_two_modules --module all --level weak   --limit 2
python run_lab.py --input input_samples --output results/phase1_two_modules --module all --level medium --limit 2
python run_lab.py --input input_samples --output results/phase1_two_modules --module all --level strong --limit 2
```

三次运行会合并写入同一份 `augmentation_records.csv`；同一张图、同一模块、同一等级
重复运行时会更新原记录，不会产生重复行。

> 仓库中不包含原始照片（`input_samples/` 和根目录照片被 `.gitignore` 排除）；
> `results/phase1_two_modules/originals/` 保留了解码后的原图参考。若要在本地复跑，
> 请先把原始照片放入 `input_samples/`。

---

## 4. 距离泛化（distance）

### 4.1 如何模拟“果穗变小”

当前没有果穗检测框，不能只缩小目标区域，因此采用**整幅图像缩小 + 保持输出尺寸不变**：

1. 按 `scale_range` 缩小整幅图像（`cv2.INTER_AREA`，避免缩小产生摩尔纹）；
2. 把缩小后的内容放回与原图同尺寸的画布；
3. 空白区域用 `cv2.copyMakeBorder(..., BORDER_REFLECT_101)` 反射填充，
   不填纯黑或纯白；
4. 在水平方向加入小范围平移，垂直方向默认略偏上（`shift_y_ratio` 多为负值），
   近似相机仰视拍摄时果穗偏上的构图；
5. 输出宽高、通道数、dtype 与原图完全一致。

果穗和背景一起变小，背景占比增大，从而近似“相机离果穗更远”的采集状态。

### 4.2 参数（`config/augmentation.yaml`）

| 等级 | scale_range | shift_x_ratio | shift_y_ratio | padding_mode |
|---|---|---|---|---|
| weak | 0.85 ~ 0.95 | -0.03 ~ 0.03 | -0.05 ~ 0.02 | reflect |
| medium | 0.70 ~ 0.85 | -0.05 ~ 0.05 | -0.08 ~ 0.03 | reflect |
| strong | 0.55 ~ 0.70 | -0.08 ~ 0.08 | -0.10 ~ 0.05 | reflect |

`padding_mode` 还支持 `replicate`（边缘拉伸），但本阶段样例按配置使用 `reflect`。

### 4.3 每张图记录的参数

CSV 和 `params_json` 中包含：

- `scale_factor`、`scale_factor_y`、`requested_scale`
- `content_size`（缩小后的内容尺寸）
- `offset_x`、`offset_y`（相对居中位置的像素偏移）
- `offset_x_ratio`、`offset_y_ratio`
- `paste_position`（缩小内容左上角在画布中的坐标）
- `padding_mode`、`padding_pixels`
- `interpolation`、`input_size`、`output_size`
- 全局 `seed`、`subseed`

> 反射填充会在边缘产生镜像内容；这是按工作单允许的 `reflect` 方式生成的。
> 若后续更希望背景自然，可在 `padding_mode` 中改用 `replicate`，或后续阶段增加
> “基于原图的模糊背景填充”。本阶段按要求保留 `reflect`。

---

## 5. 运动模糊泛化（motion_blur）

### 5.1 如何模拟“小车行驶抖动”

提供两种模式：

- **linear**：构造一条长度为 `kernel_length` 的直线，按 `angle` 旋转后归一化，
  用 `cv2.filter2D` 做方向卷积。`angle=0°` 表示水平方向。
- **shake_like**：构造 3~4 段短折线轨迹，每段方向在主方向附近做 ±20° 抖动，
  作为卷积核；它模拟“小车 + 不平整地面”的轻微不规则抖动，但不做复杂的长轨迹
  相机抖动仿真。

边界使用 `BORDER_REFLECT_101`，避免黑边。模糊后的图像尺寸保持不变。

### 5.2 参数

| 等级 | mode | kernel_length | angle |
|---|---|---|---|
| weak | linear | 3 ~ 7 | `[-15,15]` 或 `[75,105]` 两个角度带中随机 |
| medium | linear / shake_like | 7 ~ 11 | 0 ~ 180 |
| strong | linear / shake_like | 11 ~ 15 | 0 ~ 180 |

`kernel_length` 的单位是像素。默认等优先使用 `weak`，即轻到中度模糊；`strong`
仍保持果穗结构可辨认，不生成极端拖影。

`shake_like` 的每段方向抖动角度由 YAML 顶层 `motion_blur.shake_jitter_deg`
控制，默认 20°。

### 5.3 每张图记录的参数

- `blur_type`（固定为 `motion_blur`）
- `mode`（`linear` / `shake_like`）
- `kernel_length`
- `angle`（归一化到 0~180°）
- `sampled_angle`（原始采样角度，weak 可能为负值）
- `kernel_size`（实际二维卷积核形状，如 `[11, 5]`）
- `kernel_sum`（归一化后为 1）
- `border_mode`
- `shake_steps`、`shake_step_angles`、`shake_jitter_deg`（仅 shake_like）
- 全局 `seed`、`subseed`

---

## 6. 输出与参数记录

```text
<output>/
├── originals/                     # 原图（DNG 会解码为 sRGB PNG 参考图）
├── distance/
│   └── <stem>__distance__<level>.png
├── motion_blur/
│   └── <stem>__motion_blur__<level>.png
├── augmentation_records.csv       # 每张增强图的参数与质量记录
└── run_metadata.json              # 本次运行配置、随机种子、软件版本
```

`augmentation_records.csv` 的主要列：

| 列 | 含义 |
|---|---|
| `original_path` / `original_name` / `original_relpath` | 原图绝对路径、文件名、相对路径 |
| `width` / `height` | 原图分辨率 |
| `module` / `method` / `level` / `mode` | 泛化类别、具体方法、等级、模式 |
| `padding_mode` | distance 的填充方式 |
| `seed` / `subseed` | 全局种子、该图+模块+等级的子种子 |
| `params_json` | 实际采样/计算出的全部参数（JSON） |
| `output_path` / `output_width` / `output_height` | 输出路径与尺寸 |
| `quality_status` / `quality_issues` | `ok` 或 `warning`，及异常说明 |
| `mean_luma` / `overexposed_ratio` / `underexposed_ratio` / `black_border_ratio` | 质量检查统计 |
| `scale_factor` / `offset_x` / `offset_y` | 距离泛化关键参数 |
| `blur_type` / `kernel_length` / `angle` / `kernel_size` | 运动模糊关键参数 |

CSV 使用 `utf-8-sig` 编码，方便 Excel 直接打开。

---

## 7. 可复现性

- 所有随机数使用 `numpy.random.Generator`；
- 每张图片、每个模块、每个等级使用独立子种子：

  ```text
  blake2b(global_seed | 图片相对路径 | 模块名 | 等级) -> subseed
  ```

- 不使用 Python 内置 `hash()`（跨进程不稳定）；
- 在相同图片、相同 YAML、相同全局种子下，重复运行会得到逐像素一致的结果；
- 测试 `test_end_to_end_and_reproducible` 会运行两次并比较输出数组。

---

## 8. 质量检查

每次增强后检查并写入记录（**只报警，不自动删除**）：

- 输出尺寸是否与原图一致；
- 是否为三通道 RGB、`uint8`；
- 是否存在 NaN / Inf；
- 过曝（亮度 ≥ 250）比例、欠曝（亮度 ≤ 5）比例；
- 边缘接近纯黑像素比例（检查明显黑边）。

阈值在 `config/augmentation.yaml` 的 `quality` 段中修改。

---

## 9. 测试

```bash
python -m unittest discover -s tests -v
```

当前 10 项测试全部通过，覆盖：

- distance 三个等级、输入不被修改、`replicate` 填充、参数范围与可复现性；
- motion_blur 三个等级 × `linear` / `shake_like`、卷积核归一化、可复现性；
- 稳定子种子；
- 图片读取（PNG，RGB 顺序）；
- 质量检查能发现尺寸变化；
- runner 端到端：生成原图、两个模块结果、CSV，并验证两次运行逐像素一致。

---

## 10. 随附样例结果

`results/phase1_two_modules/` 使用以下输入（`input_samples/` 为副本）：

- `Image_20260916124816265.png`：3072 × 2048，横向；
- `IMG_20260918_153258.dng`：解码后 3000 × 4000，纵向。

全局种子 `20261210`，两个模块 × 三个等级 × 两张图，共 12 张增强图 + 2 张原图参考图。
所有记录的质量状态均为 `ok`。具体参数见
`results/phase1_two_modules/augmentation_records.csv`，运行说明见
`results/phase1_two_modules/README.md`。

---

## 11. 本阶段未实现 / 限制

- 只实现 `distance` 和 `motion_blur`，其他五类泛化方向未开发；
- 没有果穗检测框，距离泛化是整幅图缩放，不是只缩小果穗；
- 距离泛化的反射填充会在边缘产生镜像内容；这是工作单允许的填充方式；
- 运动模糊核长度是像素单位，若后续处理分辨率差异很大的数据，应在 YAML 中调整；
- 不批量处理整个数据集，不把增强图并入正式训练集；
- 不做多种泛化的随机组合/叠加；
- 未引入深度学习模型，未修改原始图片。
