---
title: CUDA NVCC Ch03 - The CUDA Compilation Trajectory
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-compiler-driver-nvcc/index.html#the-cuda-compilation-trajectory
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-12
description: CUDA 原始檔經過 device 前處理、cubin／PTX、fatbinary 嵌入與 host 編譯的完整軌跡
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - nvcc
  - compilation-trajectory
  - fatbinary
  - nvidia
---

# 第 3 章 The CUDA Compilation Trajectory

> 官方章節：3. The CUDA Compilation Trajectory（內含官方 Figure 1，文字說明如下）
> 索引：[[NVCC/_index|NVCC 索引]]

## 流程總覽

```
x.cu
 ├─(device 前處理) → 編譯成 PTX 與／或 cubin ─→ 放入 fatbinary ─┐
 │                                                               │ 嵌入
 └─(host 前處理) → 合成 host 程式碼（嵌入 fatbinary、轉換 <<<>>> 等擴充）
                    → host compiler（gcc/cl.exe）→ host 目的檔 x.o
```

> 上圖是依官方文字說明自行畫的簡化示意，刻意不寫內部工具名稱：官方明言內部步驟屬實作細節、會隨版本改變（見 [[CUDA-NVCC-Ch02-CompilationPhases]] §2.2）。完整流程請看官方 Figure 1。

## 步驟拆解

1. **Device 編譯**：輸入程式為 device 編譯做一次前處理，編譯成 CUDA binary（**cubin**）和／或 **PTX** 中介碼，放進 **fatbinary**。
2. **Host 編譯**：輸入程式再為 host 編譯做一次前處理，並「合成」：嵌入 fatbinary、把 CUDA 特有的 C++ 擴充（例如 kernel 啟動語法）轉成標準 C++ 結構。
3. C++ host compiler 把合成後的 host 程式碼（含嵌入的 fatbinary）編成 host 目的檔。

## 執行期

- 每當 host 程式啟動 device 程式碼時，**CUDA runtime 會檢查嵌入的 fatbinary**，挑出適合當前 GPU 的影像（SASS 或由 PTX 即時編譯）。
- 細節見 [[CUDA-NVCC-Ch05-GPUCompilation]] §5.6。

## 預設為 Whole Program Compilation

- CUDA 預設採 **whole program compilation（整程式編譯）**：device 程式碼**不能參考其他檔案中的實體**（函式／變數）。
- 此模式下 device link 步驟**沒有作用**。
- 需要跨檔參考請用 separate compilation，見 [[CUDA-NVCC-Ch06-SeparateCompilation]]。

上一章：[[CUDA-NVCC-Ch02-CompilationPhases]]｜索引：[[NVCC/_index|NVCC 索引]]｜下一章：[[CUDA-NVCC-Ch04-CommandOptions]]
