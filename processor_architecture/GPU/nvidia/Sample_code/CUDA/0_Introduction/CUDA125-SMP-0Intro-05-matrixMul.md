---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/matrixMul
source: cuda-samples-12.5/Samples/0_Introduction/matrixMul/matrixMul.cu
author: NVIDIA
published:
created: 2026-12-11
description: 矩陣乘法CUDA範例，示範shared memory tiling分塊演算法與__syncthreads()同步，CUDA平行運算最經典的教學範例
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - SharedMemory
  - TilingAlgorithm
  - MatrixMultiplication
---

# 0_Introduction/matrixMul 原始碼解析

> 檔案：`matrixMul.cu`。CUDA 平行運算中**最經典的教學範例**——矩陣乘法 $C = A \times B$，示範如何用 **shared memory 分塊（tiling）演算法**減少對全域記憶體（global memory）的重複存取，是理解 CUDA 記憶體層級（global/shared/register）協同運作最具代表性的範例。官方原始碼註解明確指出：本範例以**教學清晰度**為目標，並非效能最佳化實作（真正高效能的矩陣乘法會用到更複雜的暫存器分塊、向量化載入等技巧，例如 cuBLAS 內部實作）。

## 一、問題：為何需要 Tiling（分塊）？

若不用 shared memory，最直觀的寫法是每個執行緒直接從 global memory 讀取整列/整行資料做內積——但這代表計算一個 $N \times N$ 矩陣乘法時，矩陣 A 的每一列會被不同的輸出執行緒**重複讀取 $N$ 次**，global memory 頻寬因此成為效能瓶頸（global memory 的延遲與頻寬都遠劣於 shared memory）。Tiling 演算法的核心概念：把大矩陣切成固定大小（`BLOCK_SIZE × BLOCK_SIZE`）的小塊，讓同一個**區塊（block）**內的所有執行緒合作，先把 A、B 各自需要的子矩陣塊從 global memory **搬進 shared memory 一次**，之後區塊內的所有執行緒重複利用這份已經在 shared memory 的資料做運算——shared memory 由同一區塊的所有執行緒共用，存取延遲遠低於 global memory（概念上接近 L1 cache），藉此大幅降低對 global memory 的存取次數。

## 二、Kernel 核心邏輯——逐塊累加

```cuda
template <int BLOCK_SIZE>
__global__ void MatrixMulCUDA(float *C, float *A, float *B, int wA, int wB) {
  int bx = blockIdx.x, by = blockIdx.y;
  int tx = threadIdx.x, ty = threadIdx.y;

  int aBegin = wA * BLOCK_SIZE * by;   // 這個區塊負責的 A 子矩陣列起點
  int aEnd   = aBegin + wA - 1;        // 走訪到 A 的這一列結束
  int aStep  = BLOCK_SIZE;             // 每次沿 A 的寬度方向前進一個 tile
  int bBegin = BLOCK_SIZE * bx;        // 這個區塊負責的 B 子矩陣行起點
  int bStep  = BLOCK_SIZE * wB;        // 每次沿 B 的高度方向前進一個 tile

  float Csub = 0;  // 此執行緒負責計算的輸出元素，存在暫存器（register）中逐步累加

  for (int a = aBegin, b = bBegin; a <= aEnd; a += aStep, b += bStep) {
    __shared__ float As[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ float Bs[BLOCK_SIZE][BLOCK_SIZE];

    As[ty][tx] = A[a + wA * ty + tx];   // 每個執行緒各自搬一個元素進 shared memory
    Bs[ty][tx] = B[b + wB * ty + tx];
    __syncthreads();                    // 等全部執行緒都搬完，才能開始算

    for (int k = 0; k < BLOCK_SIZE; ++k) {
      Csub += As[ty][k] * Bs[k][tx];    // 用 shared memory 中的資料做內積累加
    }
    __syncthreads();                    // 等全部執行緒算完，才能覆寫 shared memory 進下一輪
  }

  int c = wB * BLOCK_SIZE * by + BLOCK_SIZE * bx;
  C[c + wB * ty + tx] = Csub;  // 寫回 global memory
}
```
演算法把 A 沿寬度方向、B 沿高度方向各自切成多個 `BLOCK_SIZE × BLOCK_SIZE` 的 tile，外層 `for (a, b)` 迴圈逐一走訪這些對應的 tile 配對，每一輪迴圈：(1) 區塊內每個執行緒各搬一個元素到 shared memory 陣列 `As`/`Bs`；(2) `__syncthreads()` 確保整個區塊都搬運完成後才開始計算（否則有些執行緒可能讀到還沒被填入的 shared memory）；(3) 用 shared memory 中的資料做這一個 tile 的內積貢獻，累加進暫存器變數 `Csub`；(4) 再一次 `__syncthreads()`，確保所有執行緒都用完目前這份 shared memory 資料，才能安全地在下一輪迴圈覆寫它。這個「**搬運→同步→計算→同步**」四步驟循環是 shared memory tiling 演算法的通用骨架，廣泛應用在卷積、FFT 等其他需要資料重用的平行演算法中。

## 三、兩次 `__syncthreads()` 為何都必要

第一次 `__syncthreads()`（搬運後）避免的是 **read-before-write hazard**：若無此同步，執行緒 A 可能在執行緒 B 還沒把資料寫進 `As[ty][k]` 之前就去讀取它。第二次 `__syncthreads()`（計算後）避免的是 **write-before-read hazard**：若無此同步，進入下一輪迴圈的執行緒可能已經開始覆寫 `As`/`Bs`，而同一區塊中較慢的執行緒可能還在讀取上一輪的資料做內積——shared memory 是整個區塊共用的單一記憶體區域，沒有版本控制，所以每一輪的讀取與寫入階段之間都必須用明確的執行緒同步界定清楚的邊界。

## 四、Bank Conflict 考量

`As[ty][tx]`／`Bs[ty][tx]` 這種存取模式中，同一個 warp（32 個執行緒）內相鄰的 `tx` 值會存取 shared memory 中相鄰的位址——只要 `BLOCK_SIZE` 的選擇與 shared memory 的 bank 數量（通常 32 個 bank）搭配得當，這種存取模式天生就能避免 bank conflict（同一 warp 內的執行緒分散存取不同 bank）。若 tile 的寬度或存取步幅（stride）與 bank 數量的設計不當，則可能退化成多個執行緒存取同一 bank 的序列化存取，使 shared memory 的有效頻寬大幅下降，詳細機制可參照既有筆記 `processor_architecture/GPU/nvidia/CUDA/Bank_Conflict_記憶庫衝突.md`。

## 五、Template 參數 `BLOCK_SIZE`

```cuda
template <int BLOCK_SIZE> __global__ void MatrixMulCUDA(...)
```
`BLOCK_SIZE` 做為**編譯期模板參數**而非執行期變數傳入，讓編譯器能在編譯當下就知道 `As`/`Bs` 這兩個 shared memory 陣列的確切大小，進而能展開（unroll）內層的 `for (k)` 迴圈（程式碼中的 `#pragma unroll` 提示編譯器）、做更積極的暫存器配置與指令排程最佳化——這是 CUDA 效能導向程式常見的手法：把會影響記憶體配置大小或迴圈次數的參數盡量做成編譯期常數，而非執行期才決定的變數。

## 相關筆記

- `processor_architecture/GPU/nvidia/CUDA/Bank_Conflict_記憶庫衝突.md`（既有筆記）
- `processor_architecture/GPU/nvidia/CUDA_SIMT_執行模型與Coalesced_Memory_Access.md`（既有筆記）
