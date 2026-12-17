---
title: CUDA Samples 12.5 範例解析 - 4_CUDA_Libraries/cuSolverDn_LinearSolver + cuSolverSp_LinearSolver + cuSolverSp_LowlevelCholesky + cuSolverSp_LowlevelQR + cuSolverRf
source: cuda-samples-12.5/Samples/4_CUDA_Libraries/cuSolverDn_LinearSolver/, cuSolverSp_LinearSolver/, cuSolverSp_LowlevelCholesky/, cuSolverSp_LowlevelQR/, cuSolverRf/
author: NVIDIA
published:
created: 2026-12-11
description: cuSolver函式庫——稠密矩陣(Dn)與稀疏矩陣(Sp)兩套API各自的LU/QR/Cholesky分解求解器、低階API手動控制分解流程、以及針對係數矩陣稀疏模式不變重複求解的Rf重分解加速
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/4_CUDA_Libraries
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - cuSolver
  - LinearSolver
  - Cholesky
  - QRDecomposition
  - Refactorization
---

# 4_CUDA_Libraries/cuSolver 系列範例解析（cuSolverDn/Sp_LinearSolver + 低階API + cuSolverRf）

> **cuSolver** 是建構在 cuBLAS／cuSPARSE 之上的高階線性代數求解器函式庫，封裝了 LU、QR、Cholesky 等矩陣分解演算法，用於求解線性方程組、最小平方問題等。這五篇範例分別展示其「稠密」與「稀疏」兩套 API、低階（low-level）控制介面、以及針對特定使用場景最佳化的「重分解（refactorization）」功能。

## 一、cuSolverDn vs cuSolverSp——稠密矩陣與稀疏矩陣兩套平行API

cuSolver 依矩陣的儲存方式分成兩個子函式庫：**cuSolverDN（Dense）** 針對**稠密矩陣**（所有元素都明確儲存，不論是否為零，適合矩陣本身大部分元素非零的情況），提供 LU／QR／Cholesky 三種分解；**cuSolverSP（Sparse）** 針對**稀疏矩陣**（只儲存非零元素，通常用 CSR 格式表示，適合絕大多數元素是零的大型矩陣，如本系列 [[CUDA125-SMP-4Libraries-01-ConjugateGradientFamily]] 中處理的那類矩陣），同樣提供 LU／QR／Cholesky 三種分解，但 API 介面與底層演算法策略因應稀疏資料結構而有所不同（例如 `cuSolverSp_LinearSolver` 範例直接讀入 Matrix Market 格式的稀疏矩陣檔案）。選擇哪一套 API，取決於問題矩陣本身的稀疏程度——這跟選擇 cuBLAS（稠密）或 cuSPARSE（稀疏）做基礎矩陣運算是同一種「依資料結構特性選擇對應函式庫」的設計考量。

三種分解方法的適用場景也不同：**LU 分解**適用於一般方陣；**Cholesky 分解**（`A = LLᵀ`）只適用於對稱正定矩陣，但由於只需要計算一半的資料（利用對稱性）並且數值穩定性較佳，在適用時通常比 LU 快；**QR 分解**（`A = QR`，Q 為正交矩陣）適用範圍最廣（甚至能處理非方陣的最小平方問題），但計算成本通常高於 LU／Cholesky。

## 二、Low-level API——更細緻地控制分解流程

```cpp
cusolverSpXcsrcholAnalysisHost(...);   // 階段1：分析矩陣的稀疏模式（symbolic analysis），決定分解過程中填入（fill-in）的位置
// ...
cusolverSpXcsrcholAnalysis(...);        // 裝置端版本的符號分析
// ...後續才是真正的數值分解（numeric factorization）與求解...
```
`cuSolverSp_LowlevelCholesky`／`cuSolverSp_LowlevelQR` 示範 cuSolver 的**低階 API**——相較於 `cuSolverSp_LinearSolver` 中「一行呼叫完成整個求解流程」的高階封裝，低階 API 把稀疏矩陣分解拆解成明確的多個階段：**符號分析（symbolic analysis）**先只依據矩陣的稀疏模式（哪些位置非零），不涉及實際數值，預先規劃分解過程中會產生哪些新的非零元素（fill-in）、需要配置多少記憶體；接著才是**數值分解（numeric factorization）**，真正代入數值計算分解結果。把這兩階段分開的好處在於：若需要**反覆求解多個具有相同稀疏模式、但數值不同**的矩陣（常見於疊代演算法或參數掃描），符號分析階段的結果可以重複使用，只需要重新執行數值分解階段，省去每次都重新分析稀疏模式的開銷——這個設計思路，正是下一篇 `cuSolverRf` 存在的核心理由。

## 三、cuSolverRf——針對「結構不變、數值反覆更新」場景的重分解加速

```cpp
cusolverRfHandle_t cusolverRfH;
cusolverRfSetupHost(...);    // 建立重分解控制代碼，傳入矩陣的稀疏結構與（第一次）LU分解結果作為基礎
// ...當矩陣的數值改變，但稀疏模式（非零位置）維持不變時...
cusolverRfRefactor(cusolverRfH);   // 重分解：重複使用先前符號分析的結果，只針對新的數值重新計算LU分解
cusolverRfSolve(...);               // 用重分解後的結果求解新的線性方程組
```
`cusolverRf`（Refactorization，重分解）函式庫，正是把 Low-level API 展示的「符號分析可重複使用」這個概念進一步封裝成一套專門的高效工作流程：典型使用場景是電路模擬、最佳化演算法等需要**反覆求解一系列線性方程組，其中係數矩陣的稀疏結構固定不變、但具體數值每次疊代都會更新**的應用。`cusolverRfSetupHost()` 先用第一次完整的 LU 分解結果（通常由 `cuSolverSp` 的 API 算出）建立一個重分解控制代碼，之後每當矩陣數值更新，只需要呼叫 `cusolverRfRefactor()`——跳過昂貴的符號分析與重新規劃記憶體佈局步驟，直接針對新數值重新計算分解——大幅加速這類「結構不變、數值反覆更新」場景下的重複求解效率。

## 相關筆記

- [[CUDA125-SMP-4Libraries-01-ConjugateGradientFamily]]（cuSPARSE稀疏矩陣運算的疊代法求解，與本篇cuSolver的直接法分解求解是解線性方程組的兩種互補路徑：疊代法適合極大型稀疏矩陣且只需近似解，直接法分解精確但成本較高）
- [[CUDA125-SMP-4Libraries-02-cuBLASFamily]]（cuBLAS稠密矩陣運算基礎，cuSolverDn建構於其上）
