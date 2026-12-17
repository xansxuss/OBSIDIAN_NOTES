---
title: cuBLAS Ch05 - Using the cuBLASDx API
source: https://docs.nvidia.com/cuda/cublas/index.html
author: NVIDIA Corporation
published:
created: 2026-12-17
description: cuBLASDx為預覽中的裝置端BLAS函式庫，可在CUDA kernel內部執行融合運算，獨立於CUDA Toolkit發布
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - cuBLASDx
  - device-side
  - kernel-fusion
  - nvidia
---

# 第 5 章 Using the cuBLASDx API

## 概述
cuBLASDx 是**預覽中(Preview)**的**裝置端(device-side)**函式庫，可在 **CUDA kernel 內部**直接執行 BLAS 運算。

## 重點
- 與標準 cuBLAS/cuBLASLt/cuBLASXt（皆為**主機端(host-side)**呼叫，由 CPU 發起、GPU 執行）不同，cuBLASDx 讓開發者把矩陣運算直接**融合(fuse)**進自訂 kernel 中
- 目的：降低延遲、減少額外的 kernel 啟動與記憶體往返開銷，適合需要把 BLAS 運算當作更大運算管線中一個步驟的場景（例如與其他自訂運算融合）
- **不隨 CUDA Toolkit 發布**，需另外下載安裝（屬於 NVIDIA Math Libraries 的 `*Dx` 系列裝置端函式庫家族之一，概念上與 cuFFTDx、cuSOLVERDx 等同屬一類）

## 使用情境
適合用於：手寫 CUDA kernel 中需要小型、固定尺寸矩陣運算（如深度學習的小型 GEMM 融合層、科學運算中的區域性矩陣運算）且希望避免額外呼叫主機端 API 造成的同步/延遲開銷。

---
上一章：[[cuBLAS-Ch04-cuBLASXtAPI]]｜索引：[[cuBLAS-_index|cuBLAS 索引]]｜下一章：[[cuBLAS-Ch06-LegacyAPI]]
