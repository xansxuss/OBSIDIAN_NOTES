---
title: CUDA Samples 12.5 範例解析 - 4_CUDA_Libraries/conjugateGradient + CudaGraphs + MultiBlockCG + MultiDeviceCG + Precond + UM
source: cuda-samples-12.5/Samples/4_CUDA_Libraries/conjugateGradient/, conjugateGradientCudaGraphs/, conjugateGradientMultiBlockCG/, conjugateGradientMultiDeviceCG/, conjugateGradientPrecond/, conjugateGradientUM/
author: NVIDIA
published:
created: 2026-12-11
description: cuBLAS+cuSPARSE共軛梯度法解線性方程組的六種實作變體——基礎版、CUDA Graphs封裝、單kernel多區塊CG、多GPU版、ILU0前處理加速收斂、統一記憶體版
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/4_CUDA_Libraries
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - cuBLAS
  - cuSPARSE
  - ConjugateGradient
  - UnifiedMemory
  - MultiGPU
---

# 4_CUDA_Libraries/ConjugateGradient 系列範例解析（conjugateGradient + 五個變體）

> 這六篇範例都在解同一個數學問題——用**共軛梯度法（Conjugate Gradient, CG）**疊代求解稀疏對稱正定線性方程組 `Ax = b`，差異在於結合哪些額外的 CUDA 技術（CUDA Graphs、Cooperative Groups、多 GPU、前處理子、Unified Memory）。合併成一篇筆記，以基礎版的 CG 疊代迴圈為核心，逐一說明各變體疊加的技巧。

## 一、conjugateGradient——基礎版：cuBLAS + cuSPARSE疊代迴圈

```cpp
cusparseCreate(&cusparseHandle);
cusparseCreateCsr(&matA, N, N, nz, d_row, d_col, d_val, ...);    // 用CSR稀疏格式描述矩陣A
cusparseCreateDnVec(&vecx, N, d_x, CUDA_R_32F);
cusparseSpMV(cusparseHandle, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, vecx, &beta, vecAx, ...);  // 稀疏矩陣x向量乘法 Ax
cublasSaxpy(cublasHandle, N, &alpham1, d_Ax, 1, d_r, 1);          // r = b - Ax（殘差初始化）
cublasSdot(cublasHandle, N, d_r, 1, d_r, 1, &r1);                 // r1 = r·r（殘差範數平方）

while (r1 > tol * tol && k <= max_iter) {
  cublasSaxpy(cublasHandle, N, &alpha, d_r, 1, d_p, 1);            // 更新搜尋方向p
  cusparseSpMV(cusparseHandle, ..., matA, vecp, ..., vecAx, ...);  // 計算 Ap
  cublasSdot(cublasHandle, N, d_p, 1, d_Ax, 1, &dot);              // p·Ap
  cublasSaxpy(cublasHandle, N, &a, d_p, 1, d_x, 1);                // 更新解 x += a*p
  cublasSaxpy(cublasHandle, N, &na, d_Ax, 1, d_r, 1);              // 更新殘差 r -= a*Ap
  cublasSdot(cublasHandle, N, d_r, 1, d_r, 1, &r1);                // 更新殘差範數，決定是否收斂
}
```
共軛梯度法是求解大型稀疏對稱正定線性方程組的標準疊代演算法，每一輪疊代只需要「一次稀疏矩陣向量乘法（`cusparseSpMV`）」加上「幾次向量內積與線性組合（`cublasSdot`／`cublasSaxpy`）」，不需要像直接法那樣對矩陣做昂貴的分解，非常適合大型稀疏矩陣。本範例把這個標準疊代流程直接用 **cuSPARSE**（稀疏矩陣運算函式庫，負責 `Ax`／`Ap` 這類稀疏矩陣向量乘法）搭配 **cuBLAS**（稠密向量運算函式庫，負責內積與線性組合）兩個官方函式庫的 API 呼叫組合而成——每一輪疊代都是對這兩個函式庫的幾次呼叫，不需要自己手寫底層 kernel。

## 二、各變體疊加的技巧

**conjugateGradientCudaGraphs**：
```cpp
cudaStreamBeginCapture(stream1, cudaStreamCaptureModeGlobal);
// ...照常呼叫一輪疊代內的所有cuBLAS/cuSPARSE API...
cudaStreamEndCapture(stream1, &graph);
cudaGraphLaunch(graphExec, streamForGraph);   // 之後每一輪疊代都直接重複啟動同一張圖
```
用 [[CUDA125-SMP-3Features-09-CudaGraphsFamily]] 介紹的 Stream Capture 技巧，把疊代迴圈中每一輪固定重複的那一串 cuBLAS/cuSPARSE 呼叫錄製成一張圖，之後重複疊代時直接 `cudaGraphLaunch()`，省去每次疊代都重新逐一呼叫、逐一提交驅動程式指令的 CPU 端開銷——疊代次數通常很多（可能上百上千輪），這個開銷的節省相當可觀。

**conjugateGradientMultiBlockCG**：
```cuda
cg::grid_group grid = cg::this_grid();
// 把整個CG疊代迴圈的每一步都寫成同一個kernel內部的運算，用cg::sync(grid)在步驟之間同步整個grid
cudaMallocManaged(&I, sizeof(int) * (N + 1));   // 搭配Unified Memory簡化記憶體管理
```
把整輪 CG 疊代中原本需要「多次個別 kernel 呼叫（cuSPARSE的SpMV + cuBLAS的dot/axpy各自是獨立的kernel launch）」的流程，改寫成**單一個 kernel**，kernel 內部用 Cooperative Groups 的 `cg::grid_group`／`cg::sync(grid)`（跨整個 grid 的同步，需要搭配 `cudaLaunchCooperativeKernel()` 啟動）在疊代的各步驟之間做同步——這是 [[CUDA125-SMP-2Concepts-14-reduction]] 介紹的 `reductionMultiBlockCG` 「單kernel完成跨區塊協調」技巧，應用在更複雜的多步驟疊代演算法上，省去多次 kernel 啟動之間的額外開銷。

**conjugateGradientMultiDeviceCG**：
```cpp
cudaMemAdvise(I, sizeof(int) * (N + 1), cudaMemAdviseSetReadMostly, 0);     // 提示：這塊資料主要是唯讀，可在多GPU間複製快取
cudaMemPrefetchAsync(I, sizeof(int) * N, *deviceId, stream);                 // 主動把資料預先搬到即將使用它的GPU
cudaMemAdvise(Ax + offset_Ax, ..., cudaMemAdviseSetPreferredLocation, *deviceId);  // 提示：這塊資料偏好常駐在哪個GPU
```
延伸到**多 GPU**版本，用 Cooperative Groups 的 Multi-Device 群組（讓多個 GPU 上的 kernel 能合作同步）把 CG 疊代的工作分散到多張卡——並搭配一組 Unified Memory 的**進階提示 API**：`cudaMemAdvise()` 讓程式告訴驅動程式某塊記憶體的存取模式（唯讀、偏好常駐於哪個裝置），`cudaMemPrefetchAsync()` 則主動在資料真正被存取前，就先把它搬到即將使用它的裝置上——這兩者合用能大幅降低 Unified Memory 在多 GPU 情境下因「隨用隨搬」（page fault 觸發遷移）造成的延遲，是使用 Unified Memory 搭配多 GPU 時的效能調校重點。

**conjugateGradientPrecond**：
```cpp
cusparseScsrilu02(...);   // 對矩陣A做不完全LU分解(ILU0)，產生一個近似的前處理矩陣M
// ...後續每輪疊代，用M做一次額外的三角方程求解（precondition step），再進行標準CG的其餘步驟...
```
標準 CG 的收斂速度取決於矩陣的「條件數（condition number）」——條件數越差，收斂越慢。**前處理（preconditioning）**技巧透過引入一個容易求解、且與原矩陣 `A` 相近的近似矩陣 `M`（本範例用 `cusparseScsrilu02()` 做不完全 LU 分解，ILU0，產生這樣一個近似矩陣），讓疊代實際求解的是經過 `M` 轉換過的等價問題，能大幅改善條件數、加速收斂——這是數值線性代數中處理病態（ill-conditioned）問題的標準手法，在此範例中展示如何用 cuSPARSE 的 ILU 分解函式實作。

**conjugateGradientUM**：單純把基礎版中原本用 `cudaMalloc`／`cudaMemcpy` 管理的記憶體，全部改用 `cudaMallocManaged()` 配置成 **Unified Memory**，讓 host 與 device 能用同一個指標存取同一塊記憶體（驅動程式在背後自動依存取位置搬移資料），簡化程式碼中記憶體管理與資料搬運的部分，是體會 Unified Memory 易用性與其自動遷移機制代價的最直接範例。

## 相關筆記

- [[CUDA125-SMP-3Features-09-CudaGraphsFamily]]（CUDA Graphs基礎，本篇CudaGraphs變體是其應用於疊代演算法的實例）
- [[CUDA125-SMP-2Concepts-14-reduction]]（reductionMultiBlockCG的單kernel跨區塊同步技巧，本篇MultiBlockCG變體是同一技巧應用於更複雜疊代演算法的延伸）
