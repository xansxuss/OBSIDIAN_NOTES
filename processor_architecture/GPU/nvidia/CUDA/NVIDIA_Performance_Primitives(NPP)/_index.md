---
title: NPP (NVIDIA Performance Primitives) 官方文件索引
source: https://docs.nvidia.com/cuda/npp/index.html
author: NVIDIA Corporation
published:
created: 2026-12-15
description: NPP 2D影像與訊號處理函式庫官方文件22章完整索引，涵蓋慣例說明、影像處理與訊號處理各function family
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - NPP
  - index
  - nvidia
---

# NPP 官方文件索引（backlog #70 完成）

NVIDIA 2D Image and Signal Processing Performance Primitives，CUDA 加速的影像/訊號處理函式庫。共 22 章，依官方文件 TOC 順序整理。

## 概論與慣例（Ch1~6）
| 章 | 標題 |
|----|------|
| [[NPP-Ch01-WhatIsNPP]] | What is NPP? |
| [[NPP-Ch02-GeneralConventions]] | General Conventions |
| [[NPP-Ch03-ImageProcessingConventions]] | Image Processing Conventions |
| [[NPP-Ch04-SignalProcessingConventions]] | Signal Processing Conventions |
| [[NPP-Ch05-DataTypesStructsEnums]] | Data Types, Structs, Enums, and Constants |
| [[NPP-Ch06-CoreNPPFunctions]] | Core NPP Functions |

## 影像處理函式（Ch7~16，子函式庫 NPPI*）
| 章 | 標題 | 子函式庫 |
|----|------|---------|
| [[NPP-Ch07-ImageArithmeticLogicalOperations]] | Image Arithmetic And Logical Operations | NPPIAL |
| [[NPP-Ch08-ImageColorConversionFunctions]] | Image Color Conversion Functions | NPPICC |
| [[NPP-Ch09-ImageDataExchangeInitializationFunctions]] | Image Data Exchange And Initialization Functions | NPPIDEI |
| [[NPP-Ch10-ImageFilteringFunctions]] | Image Filtering Functions | NPPIF |
| [[NPP-Ch11-ImageGeometryTransformsFunctions]] | Image Geometry Transforms Functions | NPPIG |
| [[NPP-Ch12-ImageLinearTransformsFunctions]] | Image Linear Transforms Functions | NPPIST |
| [[NPP-Ch13-ImageMorphologicalOperations]] | Image Morphological Operations | NPPIM |
| [[NPP-Ch14-ImageStatisticsFunctions]] | Image Statistics Functions | NPPIST |
| [[NPP-Ch15-ImageThresholdCompareOperations]] | Image Threshold And Compare Operations | NPPITC |
| [[NPP-Ch16-ImageMemoryManagementFunctions]] | Image Memory Management Functions | NPPISU |

## 訊號處理函式（Ch17~22，子函式庫 NPPS）
| 章 | 標題 |
|----|------|
| [[NPP-Ch17-SignalArithmeticLogicalOperations]] | Signal Arithmetic And Logical Operations |
| [[NPP-Ch18-SignalConversionFunctions]] | Signal Conversion Functions |
| [[NPP-Ch19-SignalFilteringFunctions]] | Signal Filtering Functions |
| [[NPP-Ch20-SignalInitializationFunctions]] | Signal Initialization Functions |
| [[NPP-Ch21-SignalStatisticalFunctions]] | Signal Statistical Functions |
| [[NPP-Ch22-SignalMemoryManagementFunctions]] | Signal Memory Management Functions |

## 相關／互補筆記
- CUDA Samples 12.5 的 `4_CUDA_Libraries` 分類有一篇 NPP 範例層級介紹：`CUDA125-SMP-4Libraries-04-NPPFamily.md`
- ⚠️ 舊檔 `NPP->npp8u.md` 內容已被本索引的 Ch02/Ch03/Ch05 完整涵蓋且更正確，格式也有亂碼問題，建議手動刪除
