# 第二阶段算法差异：运动模糊固定参考长度 + nonlinear_scale

基线：上一轮 `feature/scale-blur-optimization`（commit `4d41d75`）。
本分支：`feature/motion-nonlinear-scale`。

---

## 1. motion_blur

### 修改前

- `kernel_length_ref` 是范围：
  - weak 1.5~2.5
  - medium 2.5~3.5
  - strong 3.5~5.0
- 角度由包含等级的子种子采样，因此同一图片不同等级方向不同。
- 只有 weak/medium/strong 三个等级。
- 核做过归一化，但没有显式的质心/ anchor 居中和记录。

### 修改后

- 固定参考长度：
  - weak 3 px
  - medium 6 px
  - strong 10 px
  - extreme 15 px（仅测试）
- 实际核长按 `kernel_length_ref * max(H,W) / 640` 换算。
- 新增 `direction_seed`：只由全局种子 + 图片相对路径 + `motion_blur` + `direction`
  生成，不包含等级；同一图片四等级方向一致，不同图片方向独立随机。
- 新增卷积核检查：
  - `kernel_sum` 必须为 1；
  - 记录质心到几何中心偏移；
  - 记录质心到 filter2D anchor 偏移；
  - 使用质心四舍五入位置作为 anchor。
- 新增 extreme 等级；runner 支持“等级不适用于某模块时跳过”。

### 效果

3072×2048 输入：

| 等级 | 参考核长 | 源图实际核长 | 同图方向 |
|---|---|---|---|
| weak | 3 | 14 | 共用 |
| medium | 6 | 29 | 共用 |
| strong | 10 | 48 | 共用 |
| extreme | 15 | 72 | 共用 |

---

## 2. distance：保留 scale_pad，新增 nonlinear_scale

### 修改前

- 只有 `scale_pad`：整幅缩放 + reflect / replicate / blurred_reflect。
- 上一轮参数：weak 0.96~0.99、medium 0.93~0.96、strong 0.90~0.93。
- 没有非线性空间变换。

### 修改后

- `scale_pad` 完整保留，仍可通过 YAML `method: scale_pad` 使用。
- 新增 `method: nonlinear_scale`（本轮默认）：
  - 径向坐标 `t = r / R`，`R` 是当前方向到图像边界的距离；
  - 用三次 Hermite 定义 `M(t)`：
    - `M(0)=0`
    - `M(t0)=t0`
    - `M'(0)=1/center_scale`
    - `M'(t0)=1`
    - `t>=t0` 时 `M(t)=t`
  - `t0 = transition_ratio`，默认 0.7；
  - 中心附近按 `center_scale` 缩小；
  - 边界严格恒等；
  - 构建时检查严格单调、端点、边界误差、越界像素；
  - 不使用反射/纯色填充、复制叶片、深度图、检测框或分割。
- 首轮中心缩放：
  - weak 0.85
  - medium 0.70
  - strong 0.55
- `center`、`transition_ratio`、`center_scale` 均可通过 YAML 修改。
- CSV 新增中心位置、缩放、过渡、单调性、边界误差、越界像素等字段。

### 形变检查结论

- weak：轻微，果粒形状基本保持。
- medium：可见中心缩小，部分果粒略椭圆，棚架线轻微弯曲。
- strong：**失败案例，保留，不降低幅度**。多张图出现果粒拉长/水滴状、
  果梗和棚架线弯曲、叶片局部拉伸。

原因：

1. 径向映射的局部 Jacobian 在过渡区是各向异性的（径向和切向尺度不同），
   圆会变椭圆，直线会弯曲；
2. 映射中心默认是图像中心，而果穗多数不在图像中心，目标落在过渡区；
3. 没有检测/分割，不能自动把映射中心对准果穗。

映射本身满足连续、单调、边界固定、无折叠/镜像的约束；形变是形状保真度问题。

---

## 3. runner / CSV

- 新增 `BASE_LEVELS`（weak/medium/strong）和 `MOTION_LEVELS`
  （weak/medium/strong/extreme）。
- `--level extreme` 只对 motion_blur 生效；`--module all --level extreme`
  会跳过 distance 并打印提示。
- 运动方向由 runner 生成 `direction_seed`，不包含等级。
- CSV 新增：
  - `center_x`, `center_y`, `center_scale`, `transition_ratio`
  - `mapping_monotonic`, `boundary_max_error_px`, `out_of_bounds_pixels`
  - `kernel_center_offset_px`, `kernel_centroid_to_anchor_px`
  - `direction_seed`
- 原有 CSV 字段含义保持不变；`kernel_length` 仍是源图实际核长。

---

## 4. 测试

从 14 项增加到 22 项，新增/强化：

- 运动模糊 3/6/10/15 固定参考长度；
- 同图四等级方向一致、不同图片方向不同；
- 卷积核归一化与质心居中；
- 3072×2048 与 4000×3000 的 640 等效模糊长度一致；
- nonlinear_scale 三档中心缩放；
- 径向映射严格单调；
- 边界固定、无越界、无填充；
- center/transition 可配置；
- extreme 只跑 motion_blur；
- 原图不被修改。

---

## 5. 结果

- `results/phase2_round2/motion_blur/`：32 张（8 图 × 4 等级）
- `results/phase2_round2/distance/`：24 张（8 图 × 3 等级）
- `results/phase2_round2/originals/`：8 张
- `results/phase2_round2/comparison/motion_blur/`：8 张对比图
- `results/phase2_round2/comparison/nonlinear_scale/`：8 张对比图 +
  `_strong_montage.jpg`
- CSV 56 行，全部 quality ok。

运动 Laplacian ratio 均值：weak 0.080、medium 0.048、strong 0.037、extreme 0.032。

非线性映射：24 张全部 `mapping_monotonic=True`、边界误差 0、越界 0、无填充。

---

## 6. 为什么这样改

- **运动模糊**：参考 640 分辨率固定长度，解决 YOLO 640 输入后模糊强度
  不一致的问题；固定方向便于同图跨等级比较；质心 anchor 检查保证核居中。
- **非线性尺度**：希望在无检测/分割条件下改变中心尺度并保持边界，用连续
  单调径向映射避免折叠和填充；强档形变作为真实局限保留，便于后续决定是否
  引入检测框/分割或改为其他变形模型。
