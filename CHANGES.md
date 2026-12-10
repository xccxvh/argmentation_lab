# 第一阶段算法优化：修改前后差异

本文件说明 `feature/scale-blur-optimization` 分支相对 `main` 的算法变化。
基线为 `main` 的第一次提交（两个模块：distance / motion_blur）。

---

## 1. distance：从 reflect 到 blurred_reflect

### 修改前（main）

- 整幅图缩小后，用 `cv2.copyMakeBorder(..., cv2.BORDER_REFLECT_101)` 直接补边；
- 填充区与内容区都是清晰像素，边缘出现明显镜像叶片、枝条；
- 缩放范围：
  - weak 0.85~0.95
  - medium 0.70~0.85
  - strong 0.55~0.70
- 水平/垂直平移范围较大：
  - weak x ±0.03，y -0.05~0.02
  - medium x ±0.05，y -0.08~0.03
  - strong x ±0.08，y -0.10~0.05
- 只记录 `scale_factor`、`offset_x`、`offset_y`、`padding_mode`。

### 修改后（本分支）

- 新增 `blurred_reflect` 填充模式，并设为 YAML 默认：
  1. 先用 `BORDER_REFLECT_101` 生成整幅反射画布；
  2. 对整幅画布做高斯模糊，得到填充背景；
  3. 把清晰的缩小图贴回内容矩形；
  4. 用羽化 alpha 蒙版混合内容与背景，消除硬边。
- 缩放范围收窄：
  - weak 0.96~0.99
  - medium 0.93~0.96
  - strong 0.90~0.93
- 平移范围收窄为 `[-0.01, 0.01]`（x/y 都是）。
- 新增记录：
  - `content_area_ratio`
  - `padding_area_ratio`
  - `padding_blur_sigma`
  - `feather_sigma`
- 参数级质量检查：`padding_area_ratio > 20%` 时 CSV 记 `warning`，不删除图像。
- 术语调整：称为“尺度泛化”，明确不声称是真实 3D 距离模拟。

### 实现位置

- `src/distance.py`：`_blurred_reflect_composite()`、`apply()`
- `config/augmentation.yaml`：`distance.padding_blur_sigma_ratio`、`feather_sigma_ratio`、
  `levels.*.padding_mode/scale_range/shift_*`
- `src/runner.py`：`_apply_extra_quality_checks()`、新增 CSV 列

---

## 2. motion_blur：从源图像素到参考分辨率

### 修改前（main）

- YAML 参数 `kernel_length` 直接表示原图像素长度；
- 卷积核在原图上构造，长度不随分辨率换算；
- 图像送入 YOLO 640 后模糊明显减弱，且 3072×2048 与 4000×3000 的等效模糊不一致；
- 范围：
  - weak 3~7
  - medium 7~11
  - strong 11~15
- medium/strong 的 mode 包含 `linear` 和 `shake_like`。

### 修改后（本分支）

- 新增 `reference_long_side`，默认 640；
- 参数改名为 `kernel_length_ref`，表示参考分辨率下的模糊长度；
- 实际源图卷积核：

  ```text
  source_kernel = kernel_length_ref * max(H, W) / reference_long_side
  ```

  取整并保证最小 3 px；
- 记录：
  - `reference_long_side`
  - `source_long_side`
  - `kernel_length_ref`
  - `kernel_length`（源图实际整数长度）
  - `source_kernel_length_float`
  - `kernel_length_ref_effective`（反算回参考分辨率的等效长度）
- 新范围：
  - weak 1.5~2.5
  - medium 2.5~3.5
  - strong 3.5~5.0
- 第一轮三等级统一 `mode: [linear]`；`shake_like` 源码保留但 YAML 不启用。
- runner 为 motion_blur 记录 `laplacian_variance_ratio = var(after) / var(before)`。

### 实现位置

- `src/motion_blur.py`：`apply()` 中的参考分辨率换算
- `config/augmentation.yaml`：`motion_blur.reference_long_side`、
  `levels.*.kernel_length_ref`、`mode`
- `src/runner.py`：`_laplacian_variance()`、新增 CSV 列

---

## 3. runner / CSV

保留原有字段含义，新增：

| 新列 | 来源模块 | 说明 |
|---|---|---|
| `content_area_ratio` | distance | 内容面积占比 |
| `padding_area_ratio` | distance | 填充面积占比 |
| `padding_blur_sigma` | distance | 填充区模糊 sigma |
| `feather_sigma` | distance | 交界羽化 sigma |
| `source_long_side` | motion_blur | 源图最长边 |
| `reference_long_side` | motion_blur | 参考最长边 640 |
| `kernel_length_ref` | motion_blur | 参考长度 |
| `kernel_length_ref_effective` | motion_blur | 实际整数核反算的等效长度 |
| `laplacian_variance_ratio` | motion_blur | 模糊前后清晰度比 |

`kernel_length` 仍表示源图实际卷积核长度；distance 的 `method` 由
`distance_scale` 改为 `scale_generalization`，字段含义不变。

质量检查仍以 warning 为主，不自动删除图像。

---

## 4. 测试变化

从 10 项增加到 14 项，新增/强化：

- distance 三等级填充面积计算；
- `blurred_reflect` 尺寸/dtype，内容清晰、填充模糊、羽化实际执行；
- 填充面积 >20% 的 warning；
- 固定 seed 可复现；
- 3072×2048 与 4000×3000 在相同 `reference_long_side` 下的等效模糊长度一致；
- 三个模糊等级参数递增；
- 原图不被修改。

---

## 5. 结果对比

- 历史结果：`results/phase1_two_modules/`（main 阶段，reflect，旧缩放/模糊范围）
- 本轮结果：`results/phase1_optimized_bmp/`（8 张 3072×2048 BMP × 3 等级 × 2 模块）
- 对比拼图：`results/phase1_optimized_bmp/comparison/`

---

## 6. 为什么这样改

- **distance**：第一轮大幅缩小 + 硬反射会产生重复叶片/枝条，观感不自然；
  本轮缩小幅度收窄，并把填充区模糊、交界羽化，减少镜像复制；
  同时明确它是尺度泛化，不是真实距离模拟。
- **motion_blur**：旧核按源图像素定义，YOLO 640 缩放后强度不一致；
  以 640 为参考分辨率换算，保证不同源分辨率在模型输入端的模糊强度可比。
- **质量记录**：填充面积和 Laplacian ratio 让异常/强度变化可审计，
  但仍保留人工检查，不自动删除图像。
