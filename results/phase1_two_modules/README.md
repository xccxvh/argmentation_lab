# 第一阶段第一轮历史结果（distance / motion_blur）

> 本目录是 main 阶段的第一轮结果，使用旧缩放/模糊范围和 `reflect` 填充。
> 后续算法优化版结果见 `results/phase1_optimized_bmp/`。
> distance 模块应称为“尺度泛化”，不代表真实 3D 距离模拟。

## 输入

来自 `input_samples/` 的两张葡萄绿果期照片副本：

- `Image_20260916124816265.png`：3072 × 2048
- `IMG_20260918_153258.dng`：解码后 3000 × 4000（原 DNG 未修改）

## 生成命令

```bash
python run_lab.py --input input_samples --output results/phase1_two_modules --module all --level weak   --limit 2
python run_lab.py --input input_samples --output results/phase1_two_modules --module all --level medium --limit 2
python run_lab.py --input input_samples --output results/phase1_two_modules --module all --level strong --limit 2
```

全局种子：`20261210`（YAML 默认值）。

## 文件组织

```text
originals/
  Image_20260916124816265__original.png
  IMG_20260918_153258__original.png
distance/
  <stem>__distance__weak.png
  <stem>__distance__medium.png
  <stem>__distance__strong.png
motion_blur/
  <stem>__motion_blur__weak.png
  <stem>__motion_blur__medium.png
  <stem>__motion_blur__strong.png
augmentation_records.csv
run_metadata.json
```

共 12 张增强图 + 2 张原图参考。CSV 每行对应一张增强图，`params_json` 中是本次
实际采样到的全部参数；关键参数同时拆成独立列，便于筛选。

## 参数摘要

| 模块 | 等级 | 实际参数示例 |
|---|---|---|
| distance | weak | scale 0.87~0.93，水平偏移约 ±35 px，垂直偏移约 -50~+78 px，reflect |
| distance | medium | scale 0.76~0.80，偏移约 ±75~270 px，reflect |
| distance | strong | scale 0.57~0.66，偏移约 ±90~200 px，reflect |
| motion_blur | weak | linear，kernel_length 4~5，angle 约 87° / 102° |
| motion_blur | medium | linear 或 shake_like，kernel_length 9~11，angle 约 107° |
| motion_blur | strong | linear 或 shake_like，kernel_length 13~14，angle 约 148° / 159° |

具体数值以 CSV 为准。

## 说明

- 距离泛化把整幅图缩小后，用 `BORDER_REFLECT_101` 反射填充回原尺寸，因此边缘会
  出现镜像内容；这是工作单允许的填充方式，目的是避免纯黑/纯白边，同时让果穗占比
  变小、背景占比变大。
- 运动模糊只做轻到中度模糊；`strong` 仍能辨认果粒和果梗。
- 每张增强图的输出尺寸与原图完全一致，都是 RGB uint8 PNG。
- 所有记录的质量状态为 `ok`（尺寸、三通道、dtype、过曝/欠曝、黑边检查均未触发警告）。
- `run_metadata.json` 记录最后一次运行（strong）的元数据；CSV 汇总三个等级的记录。
