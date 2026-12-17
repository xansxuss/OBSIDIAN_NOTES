---
title: CUDA Binary Utilities Ch06 - nvprune
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-binary-utilities/index.html#nvprune
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-12
description: nvprune 從物件檔或靜態函式庫中剔除不需要的 GPU 架構程式碼以縮小體積。
categorization: processor_architecture/GPU/nvidia/CUDA/BinaryUtilities
tags:
  - CUDA
  - nvprune
  - static-library
  - fatbin
  - toolchain
---

# 第 6 章 nvprune

> 官方章節：6. nvprune（6.1 Usage、6.2 Command-line Options）
> 相關：[[CUDA-NVCC-Ch05-GPUCompilation]]、[[CUDA-NVCC-Ch06-SeparateCompilation]]

## 6.1 Usage
```
nvprune [options] -o <outfile> <infile>
```
- 輸入必須是 **relocatable 物件檔或靜態函式庫**（不能是已連結的執行檔）。
- 作用：只保留指定架構的 device 程式碼，其餘丟棄，縮小靜態函式庫（例如 cuBLAS static）。

```bash
nvprune -arch sm_70 libcublas_static.a -o libcublas_static70.a
```

## 6.2 Command-line Options
| 選項 | 說明 |
|------|------|
| `--arch` / `-arch <sm_XY,...>` | 要保留的架構（可多個，逗號分隔） |
| `-gencode` | 以 nvcc 風格指定保留的架構 |
| `-no-relocatable-elf` | 不保留 relocatable ELF（cubin） |
| `-o <file>` | 輸出檔 |
| `-h` | 說明 |
| `-optf <file>` | 從檔案讀取選項 |
| `-V` | 版本 |

> 注意：剪掉的架構若與執行 GPU 不符，執行時會失敗（除非保留 PTX 並允許 JIT）。

---
上一章：[[CUDA-BinUtils-Ch05-cuFilt]]｜索引：[[BinaryUtilities/_index|BinaryUtilities 索引]]｜下一章：[[CUDA-BinUtils-Ch07-Notices]]
