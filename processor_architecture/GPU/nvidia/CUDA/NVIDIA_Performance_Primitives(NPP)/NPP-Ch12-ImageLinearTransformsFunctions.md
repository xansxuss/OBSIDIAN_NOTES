---
title: NPP Ch12 - Image Linear Transforms Functions
source: https://docs.nvidia.com/cuda/npp/image_linear_transforms_functions.html
author: NVIDIA Corporation
published:
created: 2026-12-15
description: NPPIST子庫下的影像傅立葉轉換(Fourier Transforms)功能簡介
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - NPP
  - fourier-transform
  - nvidia
---

# 第 12 章 Image Linear Transforms Functions

本章內容較精簡，核心是**影像的傅立葉轉換(Fourier Transforms)**：對 2D 影像做頻域轉換，可用於頻域濾波、頻譜分析等應用。NPP 的傅立葉轉換函式與 [[cuFFT筆記|cuFFT]]（backlog #72，尚待整理）功能上有部分重疊，但以「影像」為處理單位，介面上遵循 NPPI 的 ROI/Line Step 慣例（見 [[NPP-Ch03-ImageProcessingConventions]]），較適合已經在用 NPPI 其他函式的影像處理管線直接銜接使用，不需額外處理資料佈局轉換。

---
上一章：[[NPP-Ch11-ImageGeometryTransformsFunctions]]｜索引：[[NPP-_index|NPP 索引]]｜下一章：[[NPP-Ch13-ImageMorphologicalOperations]]
