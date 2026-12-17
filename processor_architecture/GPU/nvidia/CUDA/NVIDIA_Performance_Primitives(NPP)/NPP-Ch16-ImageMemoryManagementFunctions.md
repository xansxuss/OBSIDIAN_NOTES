---
title: NPP Ch16 - Image Memory Management Functions
source: https://docs.nvidia.com/cuda/npp/image_memory_management.html
author: NVIDIA Corporation
published:
created: 2026-12-15
description: NPPISU子庫nppiMalloc_<type>_C<n>系列pitched記憶體配置器與nppiFree，對齊機制與自行配置差異
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - NPP
  - NPPISU
  - memory-allocation
  - pitched-memory
  - nvidia
---

# 第 16 章 Image Memory Management Functions

對應子函式庫 **NPPISU**，提供便利的 2D pitched 記憶體配置/釋放函式，是選用而非強制。

## 1. 配置函式家族
命名規則：`nppiMalloc_<資料型別>_C<通道數>(nWidthPixels, nHeightPixels, int *pStepBytes)`

- 涵蓋 [[NPP-Ch05-DataTypesStructsEnums]] 列出的所有基本型別（`8u`/`16u`/`16s`/`32s`/`32f`/`16sc`/`32fc` 等）× 1~4 通道的完整組合
- 回傳影像資料指標，並透過 `pStepBytes`(line step，見 [[NPP-Ch03-ImageProcessingConventions]]) 回傳每列實際位元組數
- 若裝置記憶體不足或碎片化導致配置失敗，回傳 `0`(NULL)

## 2. 釋放函式
`void nppiFree(void *pData)`：釋放用任何 `nppiMalloc_*` 配置的記憶體，**只能用來釋放這些配置器配置的記憶體**。

## 3. 設計重點
- 這些配置器分配的記憶體「可能含有額外的行尾 padding」，目的是讓每列的起始位址有良好的對齊，有益於存取效能
- **並非強制使用**：任何合法的 CUDA device 記憶體指標都可以直接交給 NPP 函式使用，line step 也沒有限制；只是未對齊時效能可能明顯下降（尤其舊世代 GPU）
- 若已用 `cudaMallocPitch` 或其他方式自行配置記憶體，可以直接使用，不必透過 `nppiMalloc`

## 4. 使用慣例
```cpp
int nStep;
Npp8u *pImg = nppiMalloc_8u_C1(640, 480, &nStep);
if (pImg == nullptr) { /* 配置失敗處理 */ }
// ... 使用 pImg 與 nStep 呼叫其他 NPPI 函式 ...
nppiFree(pImg);
```

---
上一章：[[NPP-Ch15-ImageThresholdCompareOperations]]｜索引：[[NPP-_index|NPP 索引]]｜下一章：[[NPP-Ch17-SignalArithmeticLogicalOperations]]
