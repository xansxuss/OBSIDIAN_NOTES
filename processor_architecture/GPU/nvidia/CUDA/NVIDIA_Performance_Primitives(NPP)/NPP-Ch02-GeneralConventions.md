---
title: NPP Ch02 - General Conventions
source: https://docs.nvidia.com/cuda/archive/11.8.0/npp/general_conventions_lb.html
author: NVIDIA Corporation
published:
created: 2026-12-15
description: NPP記憶體管理慣例、scratch buffer配置、函式命名總規則、Sfs整數結果縮放、NppRoundMode捨入模式
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - NPP
  - naming-convention
  - rounding-mode
  - nvidia
---

# 第 2 章 General Conventions

## 1. 記憶體管理(Memory Management)
- 與 cuFFT、cuBLAS 相同慣例：**所有指標參數皆為 device pointer**
- 基本流程：`cudaMemcpy` 把輸入從 host 搬到 device → 呼叫 NPP/自訂 kernel 處理 → 結果搬回 host
- **Scratch Buffer**：部分函式（如直方圖、統計）需要暫存緩衝區，由**呼叫者自行配置與釋放**，NPP 本身不管理。對應的 `xxxGetBufferSize` 函式會透過 host pointer 回傳所需最小大小；緩衝區內容可不初始化、可在多次呼叫間重複使用

## 2. 函式命名(Function Naming)
NPP 是 C API，沒有多載(overload)，型別與變化版本都寫在後綴：
```
npp<module><Primitive>_<datatype>[_flavor](params)
```
- `npp` 前綴：一般函式；`nppi`：影像處理；`npps`：訊號處理
- 資料型別後綴對應 [[NPP-Ch05-DataTypesStructsEnums]] 的基本型別，例如 `8u` 對應 `Npp8u`
- 若輸入輸出型別不同，後綴依「消費→產出」順序列出兩者

## 3. 整數結果縮放(Integer Result Scaling)
- 定點整數運算若溢位會被 clamp 到合法範圍（例如 `4 * 10000 = 40000` 會被夾到 `32767`）
- 帶 **`Sfs`** 後綴的函式提供 `nScaleFactor` 參數，可在 clamp 前先乘上 `2^(-nScaleFactor)`，降低資訊損失
  - 範例：`nppsSqr_8u_Sfs` 對 255 取平方，`255² = 65025` 若不縮放會被夾到 255；若 `nScaleFactor = 8`，則 `65025 × 2⁻⁸ ≈ 254.004`，四捨五入得 254
  - 中灰值 128：`128² × 2⁻⁸ = 64`

## 4. 捨入模式(Rounding Modes)
- 浮點轉整數時使用 `NppRoundMode` 列舉（詳見 [[NPP-Ch05-DataTypesStructsEnums]]）
- **多數函式預設 `NPP_RND_FINANCIAL`**（金融捨入規則，遠離零捨入）
- 部分函式額外提供 `NppRoundMode` 參數，讓呼叫者自行選擇捨入模式（例如四捨五入到最近偶數、無條件捨去等）

---
上一章：[[NPP-Ch01-WhatIsNPP]]｜索引：[[NPP-_index|NPP 索引]]｜下一章：[[NPP-Ch03-ImageProcessingConventions]]
