---
title: cuBLAS Ch07~10 - Fortran Bindings、工具整合、Acknowledgements、Notices
source: https://docs.nvidia.com/cuda/cublas/index.html
author: NVIDIA Corporation
published:
created: 2026-12-17
description: cuBLAS Fortran綁定、nvprune工具與其他函式庫整合方式，以及官方聲明/商標等行政章節彙整
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - cuBLAS
  - Fortran
  - nvprune
  - nvidia
---

# 第 7~10 章：Fortran 綁定與行政章節彙整

官方文件此四章篇幅較短，故合併為一篇筆記。

## 第 7 章 cuBLAS Fortran Bindings
提供 cuBLAS 函式的 **Fortran 語言綁定(binding)**，讓 Fortran 程式可直接呼叫 cuBLAS 的 C API。NVIDIA HPC SDK 的 `cublas` Fortran 模組即基於此綁定實作，讓 CUDA Fortran／OpenACC 程式能呼叫 cuBLAS、cuBLASXt 等函式庫，使用上會把 C 的 handle／指標管理包裝得更貼近 Fortran 語法慣例。

## 第 8 章 Interaction with Other Libraries and Tools
### 8.1 nvprune
`nvprune` 是 CUDA Toolkit 內建的命令列工具，用來**裁剪(prune)** fat binary（內含多組 GPU 架構的 cubin/PTX）中的程式碼，只留下指定目標架構(architecture)需要的部分，藉此縮小函式庫檔案體積（例如減少 `libcublas_static.a` 靜態連結後的執行檔大小，見 [[cuBLAS-Ch02-UsingCuBLASAPI]] Static Library Support 小節）。

## 第 9 章 Acknowledgements
官方文件列出 cuBLAS 部分演算法與實作所引用或致謝的第三方研究／開源專案（如特定 BLAS 演算法論文作者）。

## 第 10 章 Notices
| 子節 | 重點 |
|------|------|
| 10.1 Notice | 文件資訊不構成 NVIDIA 授權或保證；使用第三方產品可能需另行取得授權；未經 NVIDIA 書面同意不得複製文件內容；文件「現狀」提供，不含明示或默示保證，NVIDIA 總責任依產品銷售條款限制 |
| 10.2 OpenCL | OpenCL 是 Apple Inc. 商標，授權予 Khronos Group 使用 |
| 10.3 Trademarks | NVIDIA 與其標誌為 NVIDIA Corporation 在美國及其他國家的商標或註冊商標；其餘公司與產品名稱屬各自所有者 |

---
上一章：[[cuBLAS-Ch06-LegacyAPI]]｜索引：[[cuBLAS-_index|cuBLAS 索引]]
