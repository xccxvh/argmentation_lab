# 第二阶段结果：运动模糊 + 非线性尺度

## 输入

8 张 3072×2048 BMP，来自：

```text
F:\grape_dataset_pipeline\grape_data_collection\reference_images
```

BMP 原始文件不在仓库中；`originals/` 保存了解码后的 PNG 参考图。
CSV 的 `original_path` / `output_path` 是本地实际路径。

## 生成命令

```bash
# 运动模糊：四个等级
python run_lab.py --input F:\grape_dataset_pipeline\grape_data_collection\reference_images \
  --output results\phase2_round2 --module motion_blur --level weak --limit 8
# 同理 medium / strong / extreme

# 非线性尺度：三个等级
python run_lab.py --input F:\grape_dataset_pipeline\grape_data_collection\reference_images \
  --output results\phase2_round2 --module distance --level weak --limit 8
# 同理 medium / strong
```

全局种子：`20261210`。

## 文件组织

```text
originals/                          # 8 张原图参考
motion_blur/                        # 8 图 × 4 等级 = 32 张
distance/                           # 8 图 × 3 等级 = 24 张
comparison/
  motion_blur/                      # 8 张：原图 + 4 等级
  nonlinear_scale/                  # 8 张：原图 + 3 等级
  nonlinear_scale/_strong_montage.jpg  # 8 张 strong 汇总
augmentation_records.csv            # 56 行
run_metadata.json                   # 最后一次运行（distance strong）
```

## 运动模糊参数

| 等级 | kernel_length_ref @640 | 3072×2048 源图实际 | 等效回 640 |
|---|---|---|---|
| weak | 3 | 14 | 2.917 |
| medium | 6 | 29 | 6.042 |
| strong | 10 | 48 | 10.000 |
| extreme | 15 | 72 | 15.000 |

同图四等级方向一致；不同图片方向独立随机：

| 图片 | angle |
|---|---|
| trigger_000030_camera0_frame3612_rgb | 57.744 |
| trigger_000030_camera1_frame3612_rgb | 41.491 |
| trigger_000031_camera0_frame3635_rgb | 156.397 |
| trigger_000031_camera1_frame3635_rgb | 83.943 |
| trigger_000032_camera0_frame3685_rgb | 61.752 |
| trigger_000032_camera1_frame3685_rgb | 59.665 |
| trigger_000033_camera0_frame3723_rgb | 68.401 |
| trigger_000033_camera1_frame3723_rgb | 38.201 |

卷积核检查：

- `kernel_sum` 全部为 1；
- `kernel_center_offset_px` 最大 0.025；
- `kernel_centroid_to_anchor_px` 最大 0.025。

Laplacian variance ratio（模糊后/前，越低越模糊）均值：

| 等级 | mean | min | max |
|---|---|---|---|
| weak | 0.080 | 0.070 | 0.085 |
| medium | 0.048 | 0.040 | 0.053 |
| strong | 0.037 | 0.030 | 0.042 |
| extreme | 0.032 | 0.026 | 0.037 |

`extreme` 仅用于测试，不用于正式训练。

## 非线性尺度参数

| 等级 | center_scale |
|---|---|
| weak | 0.85 |
| medium | 0.70 |
| strong | 0.55 |

映射检查（24 张全部）：

- `mapping_monotonic=True`
- `boundary_max_error_px=0.0`
- `out_of_bounds_pixels=0`
- `padding_area_ratio=0.0`（非线性映射无填充）

## 形变检查（人工）

已查看 8 张非线性对比图和 strong 汇总图：

- **weak（0.85）**：中心缩小很轻，果粒形状基本保持；长棚架线有轻微弯曲。
- **medium（0.70）**：可见中心缩小，部分果粒略椭圆，棚架线有一定弯曲。
- **strong（0.55）**：**失败案例，保留**。8 张均有不同程度形变，较明显的有
  `trigger_000030_camera0`、`trigger_000031_camera0`、
  `trigger_000032_camera0`、`trigger_000033_camera0` 等：
  - 果粒拉长、呈水滴状；
  - 果梗和棚架线弯曲；
  - 叶片局部拉伸。

原因：

- 径向映射在过渡区的径向/切向局部尺度不同，圆会变椭圆、直线会弯曲；
- 默认映射中心是图像中心，而果穗多数不在图像中心，目标落在过渡区；
- 没有检测框/分割，不能自动把映射中心对准果穗；`nonlinear.center` 只能手工配置。

没有通过降低 strong 幅度来掩盖问题；strong 结果和 8 张对比图全部保留。

## 质量

- 56 条记录全部 `quality_status=ok`；
- 输出尺寸与原图一致，均为 RGB uint8 PNG；
- 原图不被修改；
- 非线性映射无越界/填充；
- 填充面积 warning 不适用于 nonlinear_scale（无填充）。
