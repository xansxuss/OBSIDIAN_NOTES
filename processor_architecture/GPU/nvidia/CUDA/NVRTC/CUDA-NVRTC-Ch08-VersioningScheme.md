---
title: CUDA NVRTC Ch08 - Versioning Scheme
source: https://docs.nvidia.com/cuda/archive/12.6.0/nvrtc/index.html#versioning-scheme
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-12
description: NVRTC 共享庫的 soname／DLL 命名規則、新版庫產生 PTX 與舊 driver 的相容問題，以及 NVRTC-builtins
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - nvrtc
  - versioning
  - soname
  - nvidia
---

# 第 8 章 Versioning Scheme

> 官方章節：8. Versioning Scheme（8.1 NVRTC Shared Library Versioning、8.2 NVRTC-builtins Library）
> 索引：[[NVRTC/_index|NVRTC 索引]]

## 8.1 NVRTC Shared Library Versioning

以 MAJOR／MINOR 表示 CUDA Toolkit 的主／次版本（CUDA 11.2：MAJOR=11、MINOR=2）。

| 平台 | CUDA Toolkit | 命名 |
|------|--------------|------|
| Linux | < 11.3 | soname = `MAJOR.MINOR` |
| Linux | 11.3 及後續 11.x | soname = `11.2` |
| Linux | 主版本 > 11（如 12.x）| soname = `MAJOR` |
| Windows | < 11.3 | `nvrtc64_XY_0.dll`（X=MAJOR、Y=MINOR）|
| Windows | 11.3 及後續 11.x | `nvrtc64_112_0.dll` |
| Windows | 主版本 > 11（如 12.x）| `nvrtc64_X0_0.dll`（X=MAJOR）|

- 因此主版本 > 11 的 Toolkit 中，NVRTC 共享庫的 soname／DLL 名稱與**同一主版本較早的次版本相同**；11.3 以後的 11.x 則與 11.2 相同。
- 結果：連結到某個 NVRTC 共享庫的 client，在 soname／DLL 名稱相符的**未來**版本上仍可運作，可享有 bug 修正與增強（但編譯器最佳化啟發式的改變也可能造成產生碼的效能波動）。

### 相容性風險與對策
- 新版 NVRTC 可能產生**舊 driver 不接受的 PTX 版本**（見 [[CUDA-BestPractices-15-CUDACompatibility]]）。
- 解法：
  1. 安裝與 NVRTC 所屬 Toolkit 相容的較新 CUDA driver；
  2. 用 NVRTC **直接編譯到 SASS**（`-arch=sm_XX`）而非 PTX。
- 也可選擇：
  - 連結 **NVRTC 靜態庫**；或
  - 自行隨附特定版本的 NVRTC 共享庫，以 `dlopen`（Linux）／`LoadLibrary`（Windows）在執行期載入。
  → 讓 client 掌控部署時實際使用的 NVRTC 版本，確保行為與效能可預期。

## 8.2 NVRTC-builtins Library
- 包含 NVRTC 套件的輔助程式碼，**僅供 NVRTC 內部使用**。
- 每個 NVRTC 函式庫**只與同一個 CUDA Toolkit 的 NVRTC-builtins 相容**。

上一章：[[CUDA-NVRTC-Ch07-TemplateHostCode]]｜索引：[[NVRTC/_index|NVRTC 索引]]｜下一章：[[CUDA-NVRTC-Ch09-MiscellaneousNotes]]
