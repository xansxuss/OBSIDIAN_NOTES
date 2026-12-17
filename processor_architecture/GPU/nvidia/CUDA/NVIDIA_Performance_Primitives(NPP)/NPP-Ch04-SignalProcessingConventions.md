---
title: NPP Ch04 - Signal Processing Conventions
source: https://docs.nvidia.com/cuda/archive/11.8.0/npp/npps_conventions_lb.html
author: NVIDIA Corporation
published:
created: 2026-12-15
description: NPPS訊號資料傳遞方式、pSrc/pDst/pSrcDst命名規則、對齊需求、nLength長度參數與相關錯誤碼
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - NPP
  - NPPS
  - signal-processing
  - nvidia
---

# 第 4 章 Signal Processing Conventions

## 1. Signal Data 傳遞方式
NPPS 函式以「指向訊號資料型別的指標」傳入訊號，**不使用自訂訊號結構體**。設計目的是方便既有專案整合：不需把資料打包/解包成 NPP 專屬格式，也不假設特定的訊號表示方式。

## 2. 參數命名規則
- **來源(Source)**：`pSrc`，通常為 `const`；多輸入為 `pSrc1`、`pSrc2`…
- **目標(Destination)**：`pDst`；多輸出為 `pDst1`、`pDst2`…
- **In-Place**：來源與輸出共用同一指標，命名為 `pSrcDst`

## 3. 對齊需求
訊號樣本須符合自然對齊：指標位址必須是該樣本型別大小的整數倍。

錯誤碼：
- `NPP_NULL_POINTER_ERROR`：指標為 NULL
- `NPP_ALIGNMENT_ERROR`：指標位址不是資料型別大小的倍數

## 4. Signal Length(`nLength`)
多數 NPPS 函式都有 `nLength` 參數，表示從資料指標起要處理的樣本數。

錯誤碼：若 `nLength` 為負數，回傳 `NPP_SIZE_ERROR` 且不執行該函式。

---
上一章：[[NPP-Ch03-ImageProcessingConventions]]｜索引：[[NPP-_index|NPP 索引]]｜下一章：[[NPP-Ch05-DataTypesStructsEnums]]
