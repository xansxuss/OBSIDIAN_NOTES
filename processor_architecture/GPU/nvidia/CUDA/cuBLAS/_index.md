---
title: cuBLAS 筆記索引
source: https://docs.nvidia.com/cuda/cublas/index.html
author: NVIDIA Corporation
published:
created: 2026-12-17
description: cuBLAS官方文件筆記總覽，涵蓋基本API/cuBLASLt/cuBLASXt/cuBLASDx/Legacy API/Fortran綁定
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - cuBLAS
  - index
  - nvidia
---

# cuBLAS 筆記索引

依官方文件章節對應的筆記清單（backlog#71，見 [[cuda-gpu-core-libs-notes]]）：

| 章節 | 筆記 | 內容 |
|------|------|------|
| Ch01 | [[cuBLAS-Ch01-Introduction]] | 函式庫定位、column-major佈局、新舊API、浮點數模擬 |
| Ch02 (上) | [[cuBLAS-Ch02-UsingCuBLASAPI]] | General Description、資料型別、Helper函式 |
| Ch02 (下) | [[cuBLAS-Ch02-LevelFunctions]] | Level-1/2/3函式參考、BLAS-like Extension |
| Ch03 | [[cuBLAS-Ch03-cuBLASLtAPI]] | 彈性GEMM介面、FP8/FP4量化scaling、Batch Invariance |
| Ch04 | [[cuBLAS-Ch04-cuBLASXtAPI]] | 多GPU主機端介面、Tiling、CPU-GPU混合計算 |
| Ch05 | [[cuBLAS-Ch05-cuBLASDxAPI]] | 裝置端BLAS函式庫(預覽中) |
| Ch06 | [[cuBLAS-Ch06-LegacyAPI]] | 舊版API(已棄用)與轉換規則 |
| Ch07~10 | [[cuBLAS-Ch07to10-FortranToolsNotices]] | Fortran綁定、nvprune工具、Acknowledgements、Notices |

## 四組 API 快速對照
| API | 定位 | 適用場景 |
|-----|------|---------|
| cuBLAS | 基本主機端 API | 一般單GPU矩陣運算 |
| cuBLASLt | 彈性GEMM介面 | 需要客製演算法/低精度量化/epilogue融合 |
| cuBLASXt | 多GPU主機端介面 | 矩陣超大、需跨多GPU分塊運算 |
| cuBLASDx | 裝置端函式庫(預覽) | 需在kernel內部融合BLAS運算 |

相關筆記：[[NPP-_index|NPP 索引]]（同屬 CUDA 核心函式庫盤點）
