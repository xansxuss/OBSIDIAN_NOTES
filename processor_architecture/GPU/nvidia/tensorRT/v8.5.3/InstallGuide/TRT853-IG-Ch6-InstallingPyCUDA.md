---
title: TRT 8.5.3 安裝指南 Ch6 — 安裝 PyCUDA
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-853/install-guide/index.html#installing-pycuda
author: NVIDIA
published: 2024-01-01
created: 2026-11-20
description: PyCUDA 安裝說明：用途、安裝指令、CUDA 升級後更新 PyCUDA 的步驟
categorization: processor_architecture/GPU/nvidia/tensorRT/v8.5.3/InstallGuide
tags:
  - TensorRT
  - TRT8.5.3
  - 安裝指南
  - PyCUDA
  - Python
  - CUDA
---

# TRT 8.5.3 安裝指南 Ch6 — 安裝 PyCUDA

> 導覽：[[TRT853-IG-Ch5-Uninstalling|← Ch5 解除安裝]] | [[TRT853-IG-Ch7-Troubleshooting|Ch7 疑難排解 →]]

## 6. 安裝 PyCUDA

### 什麼是 PyCUDA？

PyCUDA 是在 Python 中存取 NVIDIA CUDA API 的包裝函式庫，TensorRT 多數 Python 範例都使用它。

**主要功能：**
- 將完整 CUDA API 映射至 Python
- 支援執行時期程式碼生成（RTCG）
- 自動管理物件生命週期、自動錯誤檢查
- 內建 GPU 線性代數、Reduction、Scan 等功能
- 支援 FFT 與 LAPACK 附加套件

> **注意**：PyCUDA 不是 TensorRT 嚴格必要的相依，但大多數範例會用到它。

---

## 6.1 安裝步驟

> ⚠️ **警告**：若需要升級 CUDA 版本，**請勿在升級 CUDA 前安裝 PyCUDA**。請先完成 [[#6.1 更新 CUDA]] 再裝 PyCUDA。

前置條件：確認 `nvcc` 在 PATH 中。

```bash
# 先確認 NumPy 已安裝
python3 -m pip install numpy

# 安裝 PyCUDA（鎖定版本 < 2021.1 避免相容性問題）
python3 -m pip install 'pycuda<2021.1'
```

若遇到問題，可能需要**從原始碼重新編譯** PyCUDA。

---

## 6.2 更新 CUDA 後更新 PyCUDA

PyCUDA 只能與**安裝時系統上存在的** CUDA Toolkit 版本一起運作，**不會自動支援新版 CUDA**。

更新 CUDA 後更新 PyCUDA 的步驟：

```bash
# 1. 解除安裝現有 PyCUDA
pip uninstall pycuda

# 2. 升級 CUDA（參考 NVIDIA CUDA Installation Guide）

# 3. 重新安裝 PyCUDA
pip install 'pycuda<2021.1'
```
