#!/usr/bin/env python
"""统一运行入口。

用法示例：
    python run_lab.py --input 图片目录 --output 输出目录 --module distance --level weak
    python run_lab.py --input 图片目录 --output 输出目录 --module motion_blur --level weak
    python run_lab.py --input 图片目录 --output 输出目录 --module all --level weak
"""

from src.runner import main

if __name__ == "__main__":
    raise SystemExit(main())
