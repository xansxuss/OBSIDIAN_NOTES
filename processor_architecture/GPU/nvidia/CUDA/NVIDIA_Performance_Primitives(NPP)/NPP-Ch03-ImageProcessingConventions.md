---
title: NPP Ch03 - Image Processing Conventions
source: https://docs.nvidia.com/cuda/archive/11.8.0/npp/nppi_conventions_lb.html
author: NVIDIA Corporation
published:
created: 2026-12-15
description: NPPI函式命名後綴(A/Cn/Pn/C/I/M/R/Sfs)、Line Step與對齊需求、ROI定義、Masked運算、COI、鄰域取樣與邊界處理
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - NPP
  - NPPI
  - ROI
  - line-step
  - nvidia
---

# 第 3 章 Image Processing Conventions

## 1. 函式命名後綴(依字母順序組合，例：`AC4IMRSfs`)

| 後綴 | 意義 |
|------|------|
| A | 4 通道影像，alpha 通道不受影響 |
| Cn | n 個通道的 packed 像素（n=1~4） |
| Pn | n 個獨立的影像平面(planar) |
| C | 只處理一個「感興趣通道」(COI)，其他通道不變 |
| I | in-place 運算，指標為 `pSrcDst` |
| M | masked 運算，需額外 mask 影像 |
| R | 只處理矩形 ROI，需傳入 `NppiSize` |
| Sfs | 輸出前做固定縮放與飽和處理（見 [[NPP-Ch02-GeneralConventions]]） |

## 2. Image Data 與 Line Step
- 影像以「資料指標」+「line step（byte）」傳入；line step 是相鄰列之間的位元組距離，**包含行尾 padding**
- NPP 可處理任意對齊的影像，但**對齊良好時效能最佳**（較舊 GPU 上未對齊可能造成數量級效能下降）
- 用 NPP 影像配置器或 CUDA 2D 配置器（`cudaMallocPitch`）分配的記憶體已自動對齊良好

## 3. 參數命名規則

| 角色 | 單張指標 | 多張/Batch | Planar | Line Step |
|------|---------|-----------|--------|-----------|
| 來源 | `pSrc`(const) | `pSrc1,pSrc2…`／`pSrcBatchList` | `pSrc[]` | `nSrcStep`／`rSrcStep[]` |
| 目標 | `pDst` | `pDst1…`／`pDstBatchList` | `pDst[]` | `nDstStep`／`rDstStep[]` |
| In-place | `pSrcDst` | — | — | `nSrcDstStep` |
| Mask | `pMask` | — | — | `nMaskStep` |

通道選擇：`nCOI`（值為 1、2 或 3）

## 4. 對齊需求
- **2 或 4 通道**：`pData % (通道數 × 每通道大小) == 0`，line step 須為像素大小倍數
- **1 或 3 通道**：只需 `pData % sizeof(type) == 0`

錯誤碼：`NPP_STEP_ERROR`(step≤0)、`NPP_NOT_EVEN_STEP_ERROR`、`NPP_NULL_POINTER_ERROR`、`NPP_ALIGNMENT_ERROR`

## 5. ROI(Region-Of-Interest)
- ROI 起點由指標偏移決定：`pSrcOffset = pSrc + y×nSrcStep + x×PixelSize`，`PixelSize = 通道數 × sizeof(資料型別)`
  - 例：`nppiSet_16s_C4R` 的 PixelSize = 4×2 = 8
- 錯誤碼：`NPP_SIZE_ERROR`(ROI寬高為負)、`NPP_STEP_ERROR`(`widthROI×PixelSize > nLineStep`)

## 6. Masked Operation
- Mask 為 `Npp8u`：0=false，非零=true；運算只作用於 mask 非零位置（例如 masked copy 只複製這些像素）

## 7. Channel-of-Interest(COI) API
兩種選擇通道的方式：
- **指標偏移**：如 `pSrc + 1` 指向第 2 通道
- **傳入 `nCOI`**：如 `nppiMean_StdDev_8u_C3CR`

## 8. Source-Image Sampling(鄰域取樣)
- 輸出 ROI 描述的是**目標**影像的區域
- **Point-wise 運算**：一個輸出像素只讀一個輸入像素
- **Neighborhood 運算**（濾波、形態學）：一個輸出像素需讀一組鄰域
  - `oMaskSize`：決定鄰域寬高 w×h
  - `oAnchor(a,b)`：決定 mask 相對當前像素的位置，讀取區塊起點變為 `S(i-a, j-b)`

### 邊界處理三種解法
1. 縮小目標 ROI，使擴張後來源 ROI 不超出影像
2. 使用 **Border 版本函式**，選擇適當邊界模式（見 [[NPP-Ch05-DataTypesStructsEnums]] 的 `NppiBorderType`）
3. 先用 `nppiCopyConstBorder`／`nppiCopyReplicateBorder`／`nppiCopyWrapBorder` 擴張來源影像，再做鄰域運算

> 超出影像範圍的讀寫屬未定義行為，可能導致不穩定，務必採用上述方式之一。

---
上一章：[[NPP-Ch02-GeneralConventions]]｜索引：[[NPP-_index|NPP 索引]]｜下一章：[[NPP-Ch04-SignalProcessingConventions]]
