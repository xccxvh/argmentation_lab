# 葡萄绿果期图像泛化（第一阶段算法优化版）

本分支只维护两个泛化方向：

1. **distance（尺度泛化）**：通过整幅图像缩放改变果穗在画面中的表观尺度；
2. **motion_blur（轻微运动模糊）**：模拟小车行驶、路面不平整造成的轻微动态退化。

本阶段不增加其他泛化模块，不引入新的第三方依赖，保留原有工程结构、CLI、
YAML 配置、随机种子机制、CSV 记录和原图只读机制。

> 重要：distance 模块做的是**图像平面上的尺度泛化**，不是真实的 3D 距离、
> 透视或相机位姿模拟，也不能替代真实 1.5 m 采集数据。

---

## 1. 目录结构

```text
augmentation_lab/
├── config/
│   └── augmentation.yaml          # 两个模块的全部参数（weak/medium/strong）
├── src/
│   ├── __init__.py
│   ├── distance.py                # 尺度泛化（distance 模块）
│   ├── motion_blur.py             # 运动模糊 + 参考分辨率换算
│   ├── image_loader.py            # PNG/JPEG/WEBP/BMP/DNG 读取
│   └── runner.py                  # 运行、CSV 记录、质量检查
├── tests/
│   └── test_augmentation.py       # 14 项测试
├── results/
│   ├── phase1_two_modules/        # 第一轮历史结果（reflect 填充）
│   └── phase1_optimized_bmp/      # 本轮 8 张 BMP × 3 等级结果
├── CHANGES.md                     # 修改前后算法差异说明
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
# Windows
.venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` 固定了已验证版本：

```text
numpy==2.3.5
opencv-python-headless==4.11.0.86
Pillow==12.0.0
PyYAML==6.0.3
rawpy==0.25.0
```

> `rawpy` 只用于读取 DNG；只处理 PNG/JPEG/BMP 时可以不安装。
> 未激活虚拟环境时，可直接使用 `.venv\Scripts\python run_lab.py ...`。

---

## 3. 运行方式

```bash
# 两个模块一起
python run_lab.py --input 图片目录 --output 输出目录 --module all --level weak

# 单独运行
python run_lab.py --input 图片目录 --output 输出目录 --module distance --level weak
python run_lab.py --input 图片目录 --output 输出目录 --module motion_blur --level weak
```

| 参数 | 说明 |
|---|---|
| `--input` | 单张图片或图片目录（目录递归查找支持的格式） |
| `--output` | 输出目录，自动创建 |
| `--module` | `distance` / `motion_blur` / `all` |
| `--level` | `weak` / `medium` / `strong`，默认 `weak` |
| `--seed` | 覆盖 YAML 中的全局随机种子 |
| `--limit` | 最多处理图片数，默认 10；`0` 表示不限制 |
| `--config` | YAML 配置路径，默认 `config/augmentation.yaml` |

`--limit` 默认 10，避免误对全量数据集执行增强。

---

## 4. distance：尺度泛化（Scale Generalization）

### 4.1 算法说明

当前没有果穗检测框，不能只缩小目标区域，因此采用**整幅图像缩放 + 输出尺寸不变**：

1. 按 `scale_range` 缩小整幅图像（`cv2.INTER_AREA`）；
2. 把缩小后的内容放回与原图同尺寸的画布；
3. 默认使用新增的 **`blurred_reflect`** 填充：
   - 先对缩小图做 `BORDER_REFLECT_101`，得到整幅反射画布；
   - 对整幅画布做高斯模糊，得到模糊背景；
   - 把清晰缩小图贴回内容矩形，内容保持清晰；
   - 用羽化 alpha 蒙版混合清晰内容与模糊背景，消除硬拼接边；
4. 加入很小范围的水平/垂直平移；
5. 输出宽高、通道数、dtype 与原图完全一致。

与第一轮的 `reflect` 相比，`blurred_reflect` 会把边缘重复的叶片、枝条柔化，
减少“镜像复制”观感。

### 4.2 参数

| 等级 | scale_range | shift_x_ratio | shift_y_ratio | padding_mode |
|---|---|---|---|---|
| weak | 0.96 ~ 0.99 | -0.01 ~ 0.01 | -0.01 ~ 0.01 | blurred_reflect |
| medium | 0.93 ~ 0.96 | -0.01 ~ 0.01 | -0.01 ~ 0.01 | blurred_reflect |
| strong | 0.90 ~ 0.93 | -0.01 ~ 0.01 | -0.01 ~ 0.01 | blurred_reflect |

模块级参数：

- `padding_blur_sigma_ratio: 0.006`：填充区高斯模糊 sigma 相对图像短边的比例；
- `feather_sigma_ratio: 0.0025`：内容/填充交界羽化 sigma 相对短边的比例；
- 实际 `padding_blur_sigma = max(1.0, ratio × min(H, W))`，`feather_sigma` 同理。

例如 3072×2048 输入：`padding_blur_sigma ≈ 12.288`，`feather_sigma ≈ 5.12`。

`padding_mode` 仍支持 `reflect` 和 `replicate` 作为兼容选项；本轮 YAML 默认
使用 `blurred_reflect`。

### 4.3 记录与 warning

`params_json` 和 CSV 记录：

- `scale_factor`、`scale_factor_y`、`requested_scale`
- `offset_x`、`offset_y`、`offset_x_ratio`、`offset_y_ratio`
- `padding_mode`、`padding_pixels`、`paste_position`
- `content_area_ratio`：内容矩形面积 / 原图面积
- `padding_area_ratio`：1 − content_area_ratio
- `padding_blur_sigma`、`feather_sigma`
- `interpolation`、`input_size`、`output_size`

质量检查中，若 `padding_area_ratio > 20%`，CSV 的 `quality_status` 记为
`warning`，`quality_issues` 增加 `padding_area:...`；**不会删除或拒绝图像**。
当前三档缩放范围的最大填充面积约 19%，正常情况下不触发该 warning。

### 4.4 适用范围与局限

- 仅改变图像平面上的表观尺度，不模拟真实距离、透视、遮挡或光照；
- 模糊填充是合成背景，仍可能保留柔化后的边缘内容；
- 没有果穗检测框，缩放作用于整幅图，背景也一起变小；
- 不应把生成图当作真实 1.5 m 采集数据使用。

---

## 5. motion_blur：参考分辨率换算

### 5.1 为什么改

旧版卷积核直接使用原图像素长度。图像送入 YOLO 640 输入后会被缩小，原图上的
11~15 px 模糊在 640 输入中只剩约 2~3 px，模糊强度明显减弱，且不同分辨率
图片的等效模糊不一致。

本版把参数定义为**参考分辨率下的模糊长度**：

```text
source_kernel = kernel_length_ref * max(H, W) / reference_long_side
```

- `reference_long_side` 默认 640，与 YOLO 输入对齐；
- `kernel_length_ref` 是在 640 参考分辨率下期望的模糊长度；
- 源图上按最长边自动放大卷积核；
- 记录参考长度、实际源图长度和反算回参考分辨率的等效长度。

例如 3072×2048 输入，`reference_long_side=640`，放大系数为 4.8：
`kernel_length_ref=3.0` → 源图实际卷积核约 14 px，缩回 640 后约 2.92 px。

### 5.2 参数

| 等级 | mode | kernel_length_ref | 3072×2048 源图约 | 4000×3000 源图约 |
|---|---|---|---|---|
| weak | linear | 1.5 ~ 2.5 | 7 ~ 12 px | 9 ~ 16 px |
| medium | linear | 2.5 ~ 3.5 | 12 ~ 17 px | 16 ~ 22 px |
| strong | linear | 3.5 ~ 5.0 | 17 ~ 24 px | 22 ~ 31 px |

- 第一轮三个等级统一使用 `linear`，保证模糊强度可比较；
- `angle`：weak 在 `[-15,15]` 或 `[75,105]` 两个角度带随机；medium/strong 为 0~180°；
- `shake_like` 算法源码保留，但本轮 YAML 三个等级均不启用；
- 边界使用 `BORDER_REFLECT_101`，避免黑边。

### 5.3 记录

- `mode`（`linear` / `shake_like`）
- `reference_long_side`、`source_long_side`
- `kernel_length_ref`（采样值）
- `kernel_length`（源图实际整数像素长度）
- `source_kernel_length_float`（换算浮点值）
- `kernel_length_ref_effective`（实际整数核反算回参考分辨率的等效长度）
- `angle`、`sampled_angle`、`kernel_size`、`kernel_sum`
- `laplacian_variance_ratio`：运动模糊后 / 前 的灰度 Laplacian 方差比；
  越小表示清晰度下降越多。该值只记录，不自动判定通过/失败。

### 5.4 适用范围与局限

- 参考长度按最长边换算，不使用目标尺度或检测框；
- 卷积核长度取整数且最小 3 px，小图上的实际等效长度可能略大于参考长度，
  CSV 会记录实际值；
- `shake_like` 是短折线近似，不是完整相机抖动仿真；
- 不模拟滚动快门、非均匀运动或不同景深的模糊。

---

## 6. CSV 与输出

```text
<output>/
├── originals/                     # 原图参考（DNG 解码为 sRGB PNG）
├── distance/
├── motion_blur/
├── augmentation_records.csv
└── run_metadata.json
```

原有 CSV 字段含义保持不变，新增列：

| 列 | 含义 |
|---|---|
| `content_area_ratio` | 缩放内容面积 / 原图面积（distance） |
| `padding_area_ratio` | 填充面积 / 原图面积（distance） |
| `padding_blur_sigma` | 填充区实际高斯模糊 sigma（distance） |
| `feather_sigma` | 内容/填充交界羽化 sigma（distance） |
| `source_long_side` | 运动模糊源图最长边（motion_blur） |
| `reference_long_side` | 参考分辨率最长边，默认 640 |
| `kernel_length_ref` | 参考分辨率下的模糊长度 |
| `kernel_length_ref_effective` | 实际整数核反算的等效参考长度 |
| `laplacian_variance_ratio` | 模糊后 / 前 Laplacian 方差比（motion_blur） |

原有 `kernel_length` 仍表示源图实际卷积核长度；distance 的 `method` 由
`distance_scale` 更名为 `scale_generalization`，字段含义不变。

CSV 使用 `utf-8-sig` 编码，方便 Excel 打开。

---

## 7. 可复现性

- 全部随机数使用 `numpy.random.Generator`；
- 子种子由 blake2b(global_seed | 相对路径 | 模块 | 等级) 生成；
- 不使用 Python 内置 `hash()`；
- 相同图片、YAML、种子重复运行，输出逐像素一致；
- `test_end_to_end_and_reproducible` 和固定 seed 测试覆盖该行为。

---

## 8. 质量检查

每次增强后检查并写入记录（只报警，不删除）：

- 输出尺寸是否与原图一致；
- 三通道 RGB、`uint8`；
- 是否存在 NaN / Inf；
- 过曝/欠曝比例；
- 边缘纯黑像素比例；
- distance 的 `padding_area_ratio > 20%` 追加 warning；
- motion_blur 记录 Laplacian variance ratio（不设自动阈值）。

---

## 9. 测试

```bash
python -m unittest discover -s tests -v
```

当前 **14 项测试全部通过**，覆盖：

- distance 三等级填充面积计算、`blurred_reflect` 尺寸/dtype、内容清晰/填充模糊、
  羽化实际执行、固定 seed 复现、>20% padding warning、原图不被修改；
- motion_blur 参考分辨率换算、3072×2048 与 4000×3000 等效模糊长度一致、
  三等级递增、linear/shake_like 可运行、固定 seed 复现、原图不被修改；
- runner 新 CSV 字段、Laplacian variance ratio、端到端可复现；
- 图片读取与质量检查基础项。

---

## 10. 本轮样例结果

`results/phase1_optimized_bmp/`：

- 输入：8 张 3072×2048 BMP（来自
  `F:\grape_dataset_pipeline\grape_data_collection\reference_images`）；
- 8 张图 × 3 等级 × 2 模块 = **48 张增强图**；
- **8 张原图参考 PNG**；
- `augmentation_records.csv` 共 48 行，全部 `quality_status=ok`；
- `comparison/` 下 8 张对比拼图（原图 + distance 三档 + motion_blur 三档）。

仓库不包含 8 张 BMP 原始文件；`originals/` 保留了解码后的 PNG 参考，
CSV 的 `original_path`/`output_path` 记录了本地实际路径。第一轮
`results/phase1_two_modules/` 作为历史结果保留（reflect 填充、旧参数）。

---

## 11. 未实现 / 限制

- 只实现 `distance` 和 `motion_blur`；
- distance 不是真实的 3D 距离/透视模拟；
- `blurred_reflect` 的填充区是合成模糊背景，不保证与真实远处背景一致；
- motion_blur 第一轮只启用 `linear`，`shake_like` 仅保留源码；
- 不批量处理整个数据集，不把增强图并入正式训练集；
- 不引入深度学习模型，不修改原始图片。
