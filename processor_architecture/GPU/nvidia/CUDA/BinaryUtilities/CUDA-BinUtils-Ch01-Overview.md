---
title: CUDA Binary Utilities Ch01 - Overview
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-binary-utilities/index.html#overview
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-12
description: CUDA binary（cubin）是什麼，以及 cuobjdump 與 nvdisasm 的功能差異與選項記法。
categorization: processor_architecture/GPU/nvidia/CUDA/BinaryUtilities
tags:
  - CUDA
  - cubin
  - cuobjdump
  - nvdisasm
  - toolchain
---

# 第 1 章 Overview

> 官方章節：1. Overview（1.1 What is a CUDA Binary?、1.2 Differences between cuobjdump and nvdisasm、1.3 Command Option Types and Notation）
> 相關：[[CUDA-NVCC-Ch05-GPUCompilation]]、[[CUDA-NVCC-Ch03-CompilationTrajectory]]

## 1.1 What is a CUDA Binary?
- CUDA binary（**cubin**）是 **ELF 格式**檔，內含 GPU 原生機器碼（SASS）。
- `nvcc` 預設把 cubin 嵌入 host 可執行檔／物件檔（fatbin）；也可用 `nvcc -cubin` 直接輸出單獨的 cubin。
- 本文件的工具就是用來檢視、擷取、處理這些 cubin：`cuobjdump`、`nvdisasm`、`cu++filt`、`nvprune`。

## 1.2 cuobjdump 與 nvdisasm 的差異

| 項目 | cuobjdump | nvdisasm |
|------|-----------|----------|
| 可接受輸入 | host 執行檔、物件檔、靜態函式庫、external fatbin、cubin | **只接受 cubin** |
| 可抽取 PTX | ✔ | ✘ |
| 控制流程分析（CFG） | ✘ | ✔ |
| 進階顯示（life range、行號資訊…） | ✘ | ✔ |

> 實務：要看「整個執行檔裡有哪些架構／PTX」用 cuobjdump；要深入分析單一 cubin 的 SASS 與控制流程用 nvdisasm。

## 1.3 Command Option Types and Notation
- 單值選項若重複指定：**最右邊的值生效**，並印出警告。
- 清單型選項（多值）：重複指定時**累加並去除重複**。
- 長短選項皆可（例：`--function` / `-fun`），選項檔可用 `-optf`。

---
上一章：—｜索引：[[BinaryUtilities/_index|BinaryUtilities 索引]]｜下一章：[[CUDA-BinUtils-Ch02-cuobjdump]]
