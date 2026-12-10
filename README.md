# 葡萄绿果期图像泛化（第二阶段：运动模糊 + 非线性尺度）

本分支在上一轮两个模块的基础上做定向增强：

1. **motion_blur**：用 640 参考分辨率固定模糊长度，四等级（weak/medium/strong/extreme）；
2. **distance**：保留原有 `scale_pad`（reflect / blurred_reflect）基准，新增基于
   `cv2.remap` 的 `nonlinear_scale` 非线性空间变换。

本阶段只处理 RGB 图像，不使用深度图、YOLO 标注、分割、模型训练或复杂评价流程；
不引入新的第三方依赖。

> 说明：distance 模块是**图像平面的尺度泛化**，不是真实 3D 距离/透视/相机位姿模拟。

---

## 1. 目录结构

```text
augmentation_lab/
├── config/
│   └── augmentation.yaml          # 两个模块的全部参数
├── src/
│   ├── __init__.py
│   ├── distance.py                # scale_pad 基准 + nonlinear_scale
│   ├── motion_blur.py             # 640 参考分辨率线性运动模糊
│   ├── image_loader.py            # PNG/JPEG/WEBP/BMP/DNG
│   └── runner.py                  # 运行、等级过滤、CSV、质量检查
├── tests/
│   └── test_augmentation.py       # 22 项测试
├── results/
│   ├── phase1_two_modules/        # 第一轮历史结果（reflect）
│   ├── phase1_optimized_bmp/      # 第二轮前置：blurred_reflect 结果
│   └── phase2_round2/             # 本轮 32 运动模糊 + 24 非线性尺度
├── CHANGES.md                     # 第一轮算法差异
├── CHANGES_ROUND2.md              # 本轮算法差异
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
```

- `extreme` 只适用于 `motion_blur`。`--module all --level extreme` 会自动跳过
  distance，并输出提示。
- `--limit` 默认 10；建议本阶段用 `--limit 8`。
- `--seed` 可覆盖 YAML 的全局种子；本轮默认 `20261210`。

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
- motion_blur 记录 Laplacian variance ratio，不自动判定通过/失败。

---

## 9. 测试

```bash
python -m unittest discover -s tests -v
```

当前 **22 项测试全部通过**，覆盖：

- 运动模糊：3/6/10/15 参考长度、源图分辨率换算、同图四等级方向一致、
  不同图片方向不同、核归一化/居中、3072×2048 与 4000×3000 等效长度一致、
  固定 seed 复现、原图不被修改；
- nonlinear_scale：三档中心缩放、映射严格单调、边界固定、无越界/填充、
  中心与过渡参数可配置、固定 seed 复现、原图不被修改；
- scale_pad 基准：填充面积、blurred_reflect、reflect/replicate、warning；
- runner：新 CSV 字段、extreme 只跑 motion_blur、端到端复现。

---

## 10. 本轮结果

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

## 11. 未实现 / 限制

- 不实现 SAM2、Grounding DINO、RGB-D 重投影、生成式图像外扩；
- 运动模糊只做线性核，不做复杂相机轨迹；extreme 仅测试；
- nonlinear_scale 的 strong 档存在果粒/棚架形变，已保留失败案例并说明；
- nonlinear_scale 的中心位置需要手工配置，不能自动对准果穗（无检测/分割）；
- 不批量处理全量数据集，不并入正式训练集；
- 不修改原始图片。
