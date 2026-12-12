# 葡萄绿果期图像泛化（第三阶段：全局光照 + 局部叶影）

本分支保留前两轮的运动模糊与尺度泛化，并新增：

1. **motion_blur**：640 参考分辨率固定模糊长度，四等级；
2. **distance**：`scale_pad` 基准 + `nonlinear_scale` 非线性尺度；
3. **lighting**：全局同向变亮/变暗，三档强度，过曝/欠曝增量保护；
4. **shadow**：局部叶簇/细枝软阴影，三档强度，三档共用同一张掩膜。

本阶段只处理 RGB 图像，不使用深度图、YOLO 标注、分割、模型训练或复杂评价流程；
不引入新的第三方依赖。

> 说明：distance 模块是**图像平面的尺度泛化**，不是真实 3D 距离/透视/相机位姿模拟；
> lighting 只做二维 RGB 光度模拟，不估计真实曝光、太阳角度或照度。

---

## 1. 目录结构

```text
augmentation_lab/
├── config/
│   └── augmentation.yaml          # 四个模块的全部参数
├── src/
│   ├── __init__.py
│   ├── distance.py                # scale_pad 基准 + nonlinear_scale
│   ├── motion_blur.py             # 640 参考分辨率线性运动模糊
│   ├── lighting.py                # 全局光照强度
│   ├── shadow.py                  # 局部叶影/细枝阴影
│   ├── image_loader.py            # PNG/JPEG/WEBP/BMP/DNG
│   └── runner.py                  # 运行、等级过滤、CSV、质量检查、对比图
├── tests/
│   └── test_augmentation.py       # 30 项测试
├── results/
│   ├── phase1_two_modules/        # 第一轮历史结果（reflect）
│   ├── phase1_optimized_bmp/      # 第二轮前置：blurred_reflect 结果
│   ├── phase2_round2/             # 第二阶段结果（运动模糊 + 非线性尺度）
│   └── phase3_light_shadow/       # 第三阶段验收结果（本地，未提交）
├── CHANGES.md                     # 第一轮算法差异
├── CHANGES_ROUND2.md              # 第二轮算法差异
├── run_lab.py
├── requirements.txt
└── README.md
```

原始图片只读：程序只写 `--output` 目录，不覆盖输入文件。

---

## 2. 环境安装

已在 Python 3.13.9 + Windows 上验证。

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

依赖不变：`numpy`、`opencv-python-headless`、`Pillow`、`PyYAML`、`rawpy`。
`rawpy` 仅用于 DNG；本轮输入是 BMP。

---

## 3. 运行方式

```bash
# 运动模糊，四个等级
python run_lab.py --input 图片目录 --output 输出目录 --module motion_blur --level weak
python run_lab.py --input 图片目录 --output 输出目录 --module motion_blur --level medium
python run_lab.py --input 图片目录 --output 输出目录 --module motion_blur --level strong
python run_lab.py --input 图片目录 --output 输出目录 --module motion_blur --level extreme

# 非线性尺度，三个等级
python run_lab.py --input 图片目录 --output 输出目录 --module distance --level weak
python run_lab.py --input 图片目录 --output 输出目录 --module distance --level medium
python run_lab.py --input 图片目录 --output 输出目录 --module distance --level strong

# 全局光照 / 局部叶影，单档
python run_lab.py --input 图片目录 --output 输出目录 --module lighting --level weak
python run_lab.py --input 图片目录 --output 输出目录 --module shadow --level weak

# 新模块三档 + 单行四列对比图
python run_lab.py --input 图片目录 --output 输出目录 --module lighting --level all
python run_lab.py --input 图片目录 --output 输出目录 --module shadow --level all

# 光照+阴影三档 + 两行四列对比图
python run_lab.py --input 图片目录 --output 输出目录 --module light_shadow --level all
```

- `extreme` 只适用于 `motion_blur`；新模块/`light_shadow` 不支持。
- `--level all` 只适用于 `lighting` / `shadow` / `light_shadow`；旧模块或
  `--module all --level all` 会明确报错。
- `--module all` 仍只表示 distance+motion_blur；`light_shadow` 才是
  lighting+shadow。
- `--limit` 默认 10；第三阶段验收用 4 张 PNG。
- `--seed` 可覆盖 YAML 的全局种子；第三阶段验收使用 `99`。

---

## 4. motion_blur：640 参考分辨率线性模糊

### 4.1 参考分辨率换算

```text
source_kernel = kernel_length_ref * max(H, W) / reference_long_side
```

`reference_long_side` 默认 640，与 YOLO 输入对齐。这样同一模糊长度在
3072×2048 和 4000×3000 图像缩放到 640 后具有可比性。

| 等级 | kernel_length_ref @640 | 3072×2048 源图实际 | 4000×3000 源图实际 |
|---|---|---|---|
| weak | 3 px | 14 px | 19 px |
| medium | 6 px | 29 px | 38 px |
| strong | 10 px | 48 px | 63 px |
| extreme | 15 px | 72 px | 94 px |

实际卷积核长度取整且最小 3 px；CSV 同时记录参考长度、源图浮点换算值、
源图整数长度和反算回 640 的等效长度。

### 4.2 方向一致性

- 同一张图片的 weak/medium/strong/extreme **共用同一个运动方向**；
- 不同图片方向独立随机；
- 方向由 `direction_seed = blake2b(global_seed | 图片相对路径 | motion_blur | direction)`
  生成，不包含等级；
- `direction_range` 在 YAML 中配置，默认 `[0, 180]`。

### 4.3 卷积核检查

每次生成核后检查并记录：

- `kernel_sum`：归一化权重和，必须为 1（误差 1e-5 内，否则报错）；
- `kernel_center_offset_px`：质心到几何中心的距离；
- `kernel_centroid_to_anchor_px`：质心到 filter2D anchor 的距离；
- 使用质心四舍五入后的位置作为 filter2D anchor，尽量保证居中。

`extreme` 仅用于测试，不用于正式训练数据。

### 4.4 记录

`mode`、`kernel_length_ref`、`kernel_length`、`source_kernel_length_float`、
`kernel_length_ref_effective`、`reference_long_side`、`source_long_side`、
`direction_seed`、`direction_range`、`angle`、`kernel_size`、`kernel_sum`、
`kernel_center_offset_px`、`kernel_centroid_to_anchor_px`、
`laplacian_variance_ratio`（模糊后/前 Laplacian 方差比，越低越模糊）。

---

## 5. distance：scale_pad 基准 + nonlinear_scale

### 5.1 两种方法

在 YAML 中切换：

```yaml
distance:
  method: nonlinear_scale   # nonlinear_scale | scale_pad
```

- **scale_pad**（原有基准，保留）：
  - 整幅缩小 + 放回原尺寸画布；
  - 支持 `reflect` / `replicate` / `blurred_reflect`；
  - `blurred_reflect` 对填充区高斯模糊，内容/填充交界羽化。
- **nonlinear_scale**（本轮新增）：
  - 基于 `cv2.remap` 的径向非线性映射；
  - 中心区域按 `center_scale` 缩小；
  - 外围在 `transition_ratio` 内平滑过渡回边界；
  - 边界严格不动；
  - 不使用反射填充、纯色填充、复制叶片、深度图、检测框或分割。

### 5.2 非线性映射

对每个输出像素：

1. 计算它相对中心 `(cx, cy)` 的方向；
2. 沿该方向求到图像矩形边界的距离 `R`，归一化 `t = r / R`；
3. 用三次 Hermite 计算输入径向坐标 `M(t)`：

```text
M(0) = 0,  M(t0) = t0,
M'(0) = 1 / center_scale,  M'(t0) = 1,
t >= t0 时 M(t) = t
```

其中 `t0 = transition_ratio`。输出中心局部放大倍数为 `center_scale`，
在 `t0` 处平滑回到恒等映射，边界 `M(1)=1`。

4. `factor = M(t) / t`，映射回输入坐标；
5. 构建时会检查：
   - `M(t)` 严格单调（不允许折叠/镜像）；
   - `M(0)=0`、`M(1)=1`；
   - 边界像素映射误差；
   - 越界像素数必须为 0（不使用边界填充）。

### 5.3 参数

| 等级 | center_scale |
|---|---|
| weak | 0.85 |
| medium | 0.70 |
| strong | 0.55 |

YAML：

```yaml
distance:
  nonlinear:
    center: [0.5, 0.5]       # 归一化中心位置，可修改
    transition_ratio: 0.7    # 过渡范围，可修改
    interpolation: linear
    border_mode: replicate   # 仅边界插值数值保护，不产生填充区域
  levels:
    weak:   {center_scale: 0.85, ...}
    medium: {center_scale: 0.70, ...}
    strong: {center_scale: 0.55, ...}
```

### 5.4 形变检查结果（重要）

对本轮 8 张 3072×2048 图像的三档结果做了人工检查：

- **weak（0.85）**：中心缩小很轻，果粒形状基本保持；长直棚架线有轻微弯曲。
- **medium（0.70）**：可见中心缩小，部分果粒略呈椭圆，棚架线有一定弯曲。
- **strong（0.55）**：**保留为失败案例**。多张图出现明显形变：
  - 果粒被拉长/呈水滴状；
  - 果梗、棚架线弯曲；
  - 叶片局部拉伸。

原因：

- 径向映射在中心是均匀缩小，但过渡区的径向/切向局部尺度不同（Jacobian 各向异性），
  圆会被拉成椭圆，直线会弯曲；
- 默认映射中心是图像中心，而果穗多数不在图像中心，目标落在过渡区，形变更明显；
- 没有检测框/分割，程序不能自动把映射中心对准果穗；`nonlinear.center` 只能
  手工配置，不能自动对齐。

本轮按工单保持 strong=0.55，**没有通过降低幅度来掩盖缺陷**。强档结果和 8 张对比图
均保留，供人工检查。映射本身满足连续、单调、边界固定、无折叠/镜像的硬约束；
形变属于形状保真度局限，不是坐标映射 bug。

---

## 6. CSV 与输出

```text
<output>/
├── originals/
├── distance/
├── motion_blur/
├── augmentation_records.csv
└── run_metadata.json
```

本轮新增 CSV 列（原有字段含义保持不变）：

| 列 | 含义 |
|---|---|
| `center_x` / `center_y` | nonlinear_scale 归一化中心 |
| `center_scale` | 中心缩放比例 |
| `transition_ratio` | 过渡范围 |
| `mapping_monotonic` | 径向映射是否严格单调 |
| `boundary_max_error_px` | 边界映射最大误差 |
| `out_of_bounds_pixels` | 映射越界像素数（必须为 0） |
| `kernel_center_offset_px` | 卷积核质心到几何中心距离 |
| `kernel_centroid_to_anchor_px` | 卷积核质心到 anchor 距离 |
| `direction_seed` | 运动方向子种子（同图四等级相同） |

`kernel_length` 仍表示源图实际卷积核长度；`method` 现在为
`scale_pad` / `nonlinear_scale` / `motion_blur`。

---

## 7. 可复现性

- 随机数使用 `numpy.random.Generator`；
- 图片/模块/等级子种子由 blake2b 生成；
- 运动方向子种子不包含等级，保证同图四等级方向一致；
- 相同图片、YAML、种子重复运行，输出逐像素一致；
- 测试覆盖固定 seed 复现和 runner 端到端复现。

---

## 8. 质量检查

每次增强后检查并记录（只报警，不删除）：

- 输出尺寸、RGB 三通道、`uint8`；
- NaN / Inf；
- 过曝/欠曝比例；
- 边缘纯黑像素比例；
- distance 填充面积超过 20% 时追加 warning（nonlinear_scale 无填充，
  `padding_area_ratio=0`）；
- motion_blur 记录 Laplacian variance ratio，不自动判定通过/失败；
- lighting 过曝/欠曝保护退回原图时，`quality_issues` 追加
  `lighting_guard_identity`，不删除图像；
- shadow 只做局部乘法衰减，不改变坐标；质量统计沿用原 runner。

---

## 9. 测试

```bash
python -m unittest discover -s tests -v
```

当前 **30 项测试全部通过**，覆盖：

- 运动模糊：3/6/10/15 参考长度、源图分辨率换算、同图四等级方向一致、
  不同图片方向不同、核归一化/居中、3072×2048 与 4000×3000 等效长度一致、
  固定 seed 复现、原图不被修改；
- nonlinear_scale：三档中心缩放、映射严格单调、边界固定、无越界/填充、
  中心与过渡参数可配置、固定 seed 复现、原图不被修改；
- scale_pad 基准：填充面积、blurred_reflect、reflect/replicate、warning；
- lighting：亮/暗方向、三档幅度递增、绿色通道比例、过欠曝保护、JSON 回放；
- shadow：软掩膜局部性、三档同几何/递增强度、M=0 不变、JSON 回放、
  不同 mask seed 几何不同；
- runner：新 CSV 字段、extreme 只跑 motion_blur、light_shadow 6 行/双行拼图、
  旧 YAML 兼容、49→62 列合并、输出目录/输入文件保护。

---

## 10. 第二阶段结果（历史）

`results/phase2_round2/`：

- 输入：8 张 3072×2048 BMP（来自
  `F:\grape_dataset_pipeline\grape_data_collection\reference_images`）；
- **32 张运动模糊**：8 图 × 4 等级；
- **24 张非线性尺度**：8 图 × 3 等级；
- 8 张原图参考 PNG；
- `augmentation_records.csv` 共 56 行，全部 `quality_status=ok`；
- 对比图：
  - `comparison/motion_blur/`：原图 + weak/medium/strong/extreme；
  - `comparison/nonlinear_scale/`：原图 + weak/medium/strong；
  - `comparison/nonlinear_scale/_strong_montage.jpg`：8 张 strong 汇总。

运动模糊核长实际值（3072×2048）：weak 14、medium 29、strong 48、extreme 72；
同图四等级 angle 完全一致。Laplacian ratio 均值：
weak 0.080、medium 0.048、strong 0.037、extreme 0.032。

非线性映射检查：所有 24 张 `mapping_monotonic=True`、
`boundary_max_error_px=0.0`、`out_of_bounds_pixels=0`、`padding_area_ratio=0.0`。

BMP 原始文件不在仓库中；`originals/` 保留解码后的 PNG 参考。

---

## 11. 第三阶段：全局光照与局部叶影

> **版本说明**：11.2～11.6 保留第一版（commit `dbdcaf4`）的参数和实测记录，
> 作为历史对照；本轮修订参数、合成方式和正式实测结果见 **11.7**。当前
> `config/augmentation.yaml` 与 11.7 一致。

### 11.1 命令与输出

```bash
# 单模块单档
python run_lab.py --input results/phase2_round2/originals \
  --output results/phase3_smoke_light --module lighting --level medium --seed 99 --limit 1
python run_lab.py --input results/phase2_round2/originals \
  --output results/phase3_smoke_shadow --module shadow --level medium --seed 99 --limit 1

# 正式验收：两模块三档 + 两行四列对比
python run_lab.py --input results/phase2_round2/originals \
  --output results/phase3_light_shadow --module light_shadow --level all \
  --config config/augmentation.yaml --seed 99 --limit 4

# 复现
python run_lab.py --input results/phase2_round2/originals \
  --output results/phase3_repeat --module light_shadow --level all \
  --config config/augmentation.yaml --seed 99 --limit 4
```

输出：

```text
originals/<stem>__original.png
lighting/<stem>__lighting__{weak,medium,strong}.png
shadow/<stem>__shadow__{weak,medium,strong}.png
comparison/light_shadow/<stem>__comparison.jpg   # 2 行 × 4 列
augmentation_records.csv
run_metadata.json
```

单模块 `--level all` 只生成一行四列对比，目录为 `comparison/lighting/` 或
`comparison/shadow/`。`light_shadow --level weak/medium/strong` 不生成拼图。

### 11.2 lighting 参数与算法

YAML：

```yaml
lighting:
  enabled: true
  direction: random
  brighten_probability: 0.50
  max_exposure_increase: 0.03
  levels:
    weak:   {gain_ratio: [1.06,1.10], gamma_delta: [0.025,0.045], contrast: 0.010}
    medium: {gain_ratio: [1.15,1.22], gamma_delta: [0.065,0.095], contrast: 0.020}
    strong: {gain_ratio: [1.28,1.38], gamma_delta: [0.115,0.155], contrast: 0.030}
```

- 方向由独立 `light_direction_seed` 决定，同图三档共用；
- 等级 rng 只采样 gain_ratio / gamma_delta / contrast；
- bright: `g=r, gamma=1-d`；dark: `g=1/r, gamma=1+d`；
- 以 `max(R,G,B)` 查 256 项比例表，三通道共用同一比例；
- 依次尝试 mix `1.0/0.75/0.5/0.25`，选择首个满足新增过曝、欠曝均不超过
  `max_exposure_increase` 的结果；仍不满足则 mix=0、返回原图副本并追加
  `lighting_guard_identity` 警告。
- `applied` 记录 `light_direction`、`light_direction_seed`、`light_gain`、
  `light_gamma`、`light_contrast`、`light_mix`、原图/输出过欠曝比例。

### 11.3 shadow 参数与算法

YAML：

```yaml
shadow:
  enabled: true
  mask_long_side: 640
  coverage_range: [0.10, 0.35]
  sigma_ratio: [0.009, 0.022]
  leaf_count: [5, 9]
  branch_probability: 0.65
  max_attempts: 12
  levels:
    weak:   {strength: [0.12,0.18]}
    medium: {strength: [0.24,0.32]}
    strong: {strength: [0.38,0.48]}
```

- 在 `mask_long_side` 低分辨率掩膜上生成 5~9 片有方向关系的叶簇多边形，
  以 0.65 概率生成一条细枝折线；
- 只对掩膜做高斯模糊（`sigma_ratio`），再 `INTER_LINEAR` 放回原尺寸；
  `M<1/255` 置零，M=0 处原图逐像素不变；
- 同一 `shadow_mask_seed` 生成同一张掩膜，三档几何完全一致，只改变
  `shadow_strength`；
- 合成：`I'=round(I*(1-s*M))`，保留果粒/叶脉纹理；
- 覆盖率必须在 YAML 区间内且 support ≤0.65，最多尝试 12 次；失败明确报错。
- `applied` 记录 `shadow_mask_seed`、`shadow_strength`、coverage、support、
  sigma、叶片数、枝宽和完整 `geometry`。

### 11.4 CSV 与重放

原 49 列保留，按工单顺序追加 13 列，共 **62 列**：

`light_direction, light_direction_seed, light_gain, light_gamma,
light_contrast, light_mix, shadow_mask_seed, shadow_strength, shadow_coverage,
shadow_support, shadow_sigma_px, shadow_leaf_count, shadow_branch_width_px`。

`params_json` 保留完整实际参数和 shadow geometry。两个模块均提供
`replay(image, applied)`：只读取 JSON 中的实际参数，不重新抽样、不依赖当前
YAML；会校验 `method`、`algorithm_version` 和输入尺寸。CSV 合并键仍为
`(original_relpath,module,level)`，同一目录重跑替换同键。

### 11.5 第三阶段验收结果

- 输入：`results/phase2_round2/originals` 排序前 4 张 3072×2048 PNG；
- 正式输出 `results/phase3_light_shadow/`：
  - 4 张原图参考；
  - 12 张 lighting；
  - 12 张 shadow；
  - 4 张 2048×832 对比图；
  - CSV 24 行、62 列；
  - metadata：modules `[lighting, shadow]`，level `all`，image_count 4，
    outputs_written 24，failures 0。
- 24/24 PNG 与 `results/phase3_repeat/` 逐像素一致；
- 24/24 行 JSON replay 与输出逐像素一致；
- 两张独立 medium（lighting/shadow）与正式批次首图中档逐像素一致；
- 正式目录原命令重跑后 CSV 仍为 24 行；
- 输入 8 张 PNG 的 SHA-256 前后一致。

实际方向（与工单预测表一致）：

| original_relpath | 方向 |
|---|---|
| trigger_000030_camera0... | dark |
| trigger_000030_camera1... | bright |
| trigger_000031_camera0... | dark |
| trigger_000031_camera1... | bright |

光照三档 mix 均为 1.0，未触发回退；四张样图中新增过曝比例最大约
0.0002（远低于 0.03），欠曝无新增。三档输出灰度均值可分辨，绿色主通道
比例保持。

阴影实际 coverage 0.199~0.322，support 0.243~0.386，强度 0.139~0.455；
同图三档 geometry 完全相同。人工查看 4 张拼图和一张偏暗/一张偏亮 strong PNG：
阴影局部、软边、无硬矩形/全图蒙灰/明显重复；果粒和叶脉纹理保留。
阴影整体偏大、偏软，叶簇轮廓在部分图上不够清晰；位置随机，未对准果穗
（无检测/分割），这是本方法的已知局限。

### 11.6 第三阶段局限

- lighting 只是二维 RGB 光度模拟，不估计真实曝光/太阳角度/照度；
- 纯白/高饱和像素在 tone 曲线端点锚定，变化较小；
- 保护逻辑可能降低 mix 或退回原图，CSV 会记录实际 mix 和 warning；
- shadow 是低分辨率软掩膜放回原尺寸，边缘柔度和叶簇轮廓受 sigma 影响；
- shadow 位置随机，不能保证落在果穗上；贴纸感/悬浮感需人工继续检查；
- 不实现深度、检测、分割、生成式补背景或新增强模块。

---

### 11.7 修订版：保留透光缝隙与暗部果粒

本轮针对第一版 frame3635 camera1 的失败样图做了以下修改：

- 光照只改配置，保留 `_tone_scale` 曲线；三档增益/γ 更强；
- 叶影缩小半径和覆盖率、增加叶尖不规则度、约 1/3 从画面边缘伸入；
- 阴影合成前按原图亮度计算连续接收权重，保护纯白缝隙和暗部果粒；
- `light_shadow --level all` 在随机方向下生成 Bright / Dark / Shadow 三行对比，
  正式方向标 `Saved`，反方向只作 `Preview only` 预览，不写 PNG/CSV。

修订 YAML：

```yaml
lighting:
  levels:
    weak:   {gain_ratio: [1.18,1.22], gamma_delta: [0.05,0.07], contrast: 0.010}
    medium: {gain_ratio: [1.43,1.53], gamma_delta: [0.11,0.14], contrast: 0.020}
    strong: {gain_ratio: [1.62,1.76], gamma_delta: [0.145,0.175], contrast: 0.030}

shadow:
  coverage_range: [0.04, 0.14]
  sigma_ratio: [0.004, 0.009]
  leaf_count: [4, 7]
  leaf_radius_ratio: [0.07, 0.13]
  tone_guard:
    dark_range: [20, 85]
    dark_floor: 0.35
    highlight_range: [200, 248]
  levels:
    weak:   {strength: [0.10,0.15]}
    medium: {strength: [0.19,0.25]}
    strong: {strength: [0.29,0.36]}
```

阴影算法版本升至 2；`_blend` 使用 `M_eff = M · W`，其中
`W = [dark_floor + (1-dark_floor)·smoothstep(Y,20,85)] ·
[1-smoothstep(Y,200,248)]`。Y≥248 的像素 W=0，输出保持原值；Y≤20 的
暗部保留 0.35 权重。旧 v1 JSON 仍按旧公式重放，v2 缺少 `tone_guard`
字段会报错；`tone_guard` 只写入 `params_json`，CSV 仍为 62 列。

中性灰 128 数值核对（区间中点、mix=1）：

| 方向 | Weak | Medium | Strong |
|---|---:|---:|---:|
| 变亮 | 145.0 | 163.9 | 174.8 |
| 变暗 | 111.2 | 93.0 | 82.5 |

正式实测（4 张 PNG，seed=99，`results/phase3_light_shadow/`）：

- 4 原图、12 光照、12 阴影、4 张 **2048×1248** 三行拼图；
- CSV 24 行、62 列，全部 `quality_status=ok`；
- metadata：modules `[lighting, shadow]`，level `all`，image_count 4，
  outputs_written 24，failures 0；
- 所有光照 `light_mix=1.0`，未触发保护回退；新增过曝最大约 0.0004，
  欠曝无新增；
- 阴影 coverage 0.042～0.115，support 0.090～0.195，强度 0.116～0.343；
  同图三档 geometry 完全相同。`shadow_coverage` / `shadow_support` 仍表示
  几何掩膜，不代表最终变暗比例（tone_guard 会进一步降低有效衰减）。
- 本轮只更新正式目录 `results/phase3_light_shadow/`；旧的
  `phase3_smoke_*`、`phase3_repeat` 按工单未自动删除，也未再生成新测试目录。

| 图片 | 正式光照方向 | 光照均值 Weak/Medium/Strong | 阴影 coverage/support |
|---|---|---|---|
| 30c0 frame3612 | dark | 151.7 / 142.8 / 136.2 | 0.042 / 0.090 |
| 30c1 frame3612 | bright | 173.5 / 182.8 / 187.5 | 0.098 / 0.141 |
| 31c0 frame3635 | dark | 132.6 / 123.5 / 117.5 | 0.092 / 0.147 |
| 31c1 frame3635 | bright | 160.1 / 169.5 / 177.6 | 0.115 / 0.195 |

frame3635 camera1 同帧复核：

- 上部白色透光窗（约 20×20，坐标按 2048×1365 换算）：
  - 原图 / 光照 Weak / 光照 Strong / 阴影 Strong 的 RGB 中位数均为
    **(255,255,255)**；
  - 第一版阴影 Strong 为 (141,141,141)，本轮已消除灰蒙层；
- 左侧果粒窗口：原图 (54,79,49)，阴影 Strong 仍为 (54,79,49)，
  未再压暗；光照 Weak/Strong 分别为 (65,96,59)/(88,129,80)；
- 原始 `Y≥248` 的 982,399 个像素在阴影 Strong 中与原始 RGB 完全相同；
- 12 张阴影 PNG 全部满足 `Y≥248` 像素与原始逐像素一致。

人工观察：

- 三行拼图能区分 Bright/Dark 正式与预览，正式方向标 Saved；
- 白色透光缝隙不再发灰；果粒、果梗和叶脉在光照后仍可辨认；
- 阴影变小、变软，有透光间隙，不再跨背景/藤蔓形成整片灰暗；
- 未发现明显硬矩形、全图蒙灰或明显亮圈；
- 阴影整体偏小偏软：30c0 的 coverage 仅 0.042，Strong 观感较弱；
  512 预览中叶簇轮廓仍不够清晰。这是本轮“先消除灰蒙层”的取舍，
  仍需人工最终确认。

## 12. 未实现 / 限制

- 不实现 SAM2、Grounding DINO、RGB-D 重投影、生成式图像外扩；
- 运动模糊只做线性核，不做复杂相机轨迹；extreme 仅测试；
- nonlinear_scale 的 strong 档存在果粒/棚架形变，已保留失败案例并说明；
- nonlinear_scale 的中心位置需要手工配置，不能自动对准果穗（无检测/分割）；
- 不批量处理全量数据集，不并入正式训练集；
- 不修改原始图片。
