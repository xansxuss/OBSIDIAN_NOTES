---
title: TensorRT 10.5.0 Installation Guide Ch01 - Overview
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/install-guide/index.html#overview
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: TensorRT 10.5.0 Installation Guide 第 1 章：TensorRT 的定位、API 與混合精度支援。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/InstallGuide
tags:
  - TensorRT
  - tensorRT
  - nvidia
  - GPU
  - inference
  - v10-5-0
  - install-guide
---

# 1. Overview

> 官方頁面：<https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/install-guide/index.html#overview>（TensorRT 10.5.0，取自官方存檔）；章號與官方一致；官方 PDF `TensorRT-Installation-Guide.pdf`（同資料夾）。本篇為繁體中文濃縮重點版，完整內容請見官方頁面。

相關筆記：[[tensorRT]]

## 重點

- TensorRT 的核心是 NVIDIA GPU 上的高效能推論 C++ 函式庫：輸入「網路定義 + 已訓練參數」，產生高度最佳化的 runtime engine。
- 提供 C++ 與 Python API，可用 Network Definition API 建網路，或用 ONNX parser 載入既有模型；會套用圖最佳化、layer 融合等最佳化（詳見 [[TRT1050-DG-Ch01-Introduction]]）。
- 在 Turing、Ampere、Ada Lovelace、Hopper 架構上提供可選的高速混合精度能力。

---
上一篇：[[TRT1050-IG-Intro]]｜索引：[[tensorRT/v10.5.0/InstallGuide/_index|索引]]｜下一篇：[[TRT1050-IG-Ch02-GettingStarted]]
