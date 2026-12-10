# 第一阶段优化版样例结果（8 张 BMP × 3 等级）

## 输入

8 张 3072×2048 BMP 来自：

```text
F:\grape_dataset_pipeline\grape_data_collection\reference_images
```

文件名：

```text
trigger_000030_camera0_frame3612_rgb.bmp
trigger_000030_camera1_frame3612_rgb.bmp
trigger_000031_camera0_frame3635_rgb.bmp
trigger_000031_camera1_frame3635_rgb.bmp
trigger_000032_camera0_frame3685_rgb.bmp
trigger_000032_camera1_frame3685_rgb.bmp
trigger_000033_camera0_frame3723_rgb.bmp
trigger_000033_camera1_frame3723_rgb.bmp
```

BMP 原始文件不在本仓库中；`originals/` 保存了解码后的 PNG 参考图。
CSV 的 `original_path` / `output_path` 是本地实际路径。

## 生成命令

```bash
python run_lab.py --input F:\grape_dataset_pipeline\grape_data_collection\reference_images \
  --output results\phase1_optimized_bmp --module all --level weak --limit 8

python run_lab.py --input F:\grape_dataset_pipeline\grape_data_collection\reference_images \
  --output results\phase1_optimized_bmp --module all --level medium --limit 8

python run_lab.py --input F:\grape_dataset_pipeline\grape_data_collection\reference_images \
  --output results\phase1_optimized_bmp --module all --level strong --limit 8
```

全局种子：`20261210`（YAML 默认值）。

## 文件组织

```text
originals/                 # 8 张原图参考 PNG
distance/                  # 8 张图 × 3 等级 = 24 张
motion_blur/               # 8 张图 × 3 等级 = 24 张
comparison/                # 8 张对比拼图（原图 + 6 个增强）
augmentation_records.csv   # 48 行参数与质量记录
run_metadata.json          # 最后一次运行（strong）的元数据
```

对比拼图布局：上排为原图、distance weak/medium/strong；下排为
motion_blur weak/medium/strong（左下角留空）。

## 参数摘要

以下数值来自第一张图 `trigger_000030_camera0_frame3612_rgb`，仅作示例；
每张图的实际采样值见 CSV。

| 等级 | distance scale | distance padding | distance sigma | motion k_ref | motion 源图 k | motion 等效 k_ref | Laplacian ratio |
|---|---|---|---|---|---|---|---|
| weak | 0.989909 | 0.020242 | 12.288 | 2.2672 | 11 | 2.2917 | 0.081306 |
| medium | 0.947917 | 0.101608 | 12.288 | 3.3899 | 16 | 3.3333 | 0.069852 |
| strong | 0.910482 | 0.170875 | 12.288 | 3.9388 | 19 | 3.9583 | 0.054961 |

说明：

- distance 的 `padding_blur_sigma = 0.006 × min(H,W)`，3072×2048 输入为 12.288；
- `feather_sigma = 0.0025 × min(H,W)`，3072×2048 输入为 5.12；
- motion_blur 的 `reference_long_side=640`，3072×2048 的换算系数为 4.8；
- Laplacian ratio 越小表示模糊后清晰度下降越多，只记录，不作为通过/失败阈值。

## 质量检查

- 48 条记录全部 `quality_status=ok`；
- 无 `padding_area_ratio > 20%` 的 warning（strong 最大约 17~19%）；
- 输出尺寸与原图一致，均为 RGB uint8 PNG；
- 原图不被修改。

## 适用范围

- 本轮只覆盖 3072×2048 BMP；4000×3000 的参考分辨率换算一致性由
  `tests/test_augmentation.py::MotionBlurTests::test_reference_resolution_consistency`
  用合成图验证；
- distance 是图像平面尺度泛化，不是真实 3D 距离模拟；
- 结果仅供人工检查，不并入正式训练集。
