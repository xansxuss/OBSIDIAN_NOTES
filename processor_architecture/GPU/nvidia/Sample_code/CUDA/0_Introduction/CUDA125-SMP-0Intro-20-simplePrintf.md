---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/simplePrintf
source: cuda-samples-12.5/Samples/0_Introduction/simplePrintf/simplePrintf.cu
author: NVIDIA
published:
created: 2026-12-11
description: 示範裝置端printf()的使用與二維grid/三維block的全域索引計算公式，輸出經緩衝並於cudaDeviceSynchronize時沖刷
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - DevicePrintf
  - MultiDimensionalIndex
  - Debugging
---

# 0_Introduction/simplePrintf 原始碼解析

> 檔案：`simplePrintf.cu`。示範裝置端 `printf()` 的使用——CUDA kernel 內可直接呼叫標準 C 的 `printf`，用於除錯或觀察個別執行緒的行為；同時示範**二維 grid × 三維 block** 的執行緒全域索引計算公式，是比前面範例（多為一維索引）更完整的索引算式參考。

## 一、二維 Grid × 三維 Block 的索引計算

```cuda
dim3 dimGrid(2, 2);       // 2x2 的格線（共4個區塊）
dim3 dimBlock(2, 2, 2);   // 每個區塊 2x2x2 = 8 個執行緒
testKernel<<<dimGrid, dimBlock>>>(10);
```
```cuda
__global__ void testKernel(int val) {
  printf("[%d, %d]:\t\tValue is:%d\n",
         blockIdx.y * gridDim.x + blockIdx.x,                                  // 區塊的「線性」編號
         threadIdx.z * blockDim.x * blockDim.y + threadIdx.y * blockDim.x + threadIdx.x,  // 執行緒在區塊內的「線性」編號
         val);
}
```
CUDA 的 `blockIdx`／`threadIdx`／`blockDim`／`gridDim` 都是最多三維的向量型別（`.x`/`.y`/`.z`），實際應用中常需要把這些多維座標換算成單一的**線性編號**（方便對應到一維陣列索引）：
- **區塊線性編號**：`blockIdx.y * gridDim.x + blockIdx.x`——這是標準的「以列為主（row-major）」二維轉一維公式：先把 `y` 座標乘上每列的寬度（`gridDim.x`），再加上 `x` 座標。
- **執行緒線性編號**：`threadIdx.z * (blockDim.x * blockDim.y) + threadIdx.y * blockDim.x + threadIdx.x`——同樣邏輯延伸到三維：先把 `z` 座標乘上每一「層」的執行緒總數（`blockDim.x * blockDim.y`），再加上該層內用 `y, x` 算出的二維線性編號。這組公式是任何需要處理多維 grid/block 配置程式的通用轉換公式，值得與前面範例中反覆出現的一維版本（`blockIdx.x * blockDim.x + threadIdx.x`）對照記憶。

## 二、裝置端 printf 的輸出緩衝機制

```cuda
testKernel<<<dimGrid, dimBlock>>>(10);
cudaDeviceSynchronize();   // 這裡才真正把裝置端printf的輸出沖刷到主控台
```
裝置端 `printf()` 並非即時把文字送到主控台——每個執行緒呼叫 `printf` 時，輸出內容會先寫入裝置上一塊專屬的**循環緩衝區（circular buffer）**，直到下一次主機端呼叫會造成同步的操作（如 `cudaDeviceSynchronize()`、`cudaStreamSynchronize()`，或程式結束前的隱性同步）時，這塊緩衝區的內容才會被「沖刷（flush）」出來依序印出。這個緩衝區大小有上限（預設通常為 1MB，可用 `cudaDeviceSetLimit(cudaLimitPrintfFifoSize, size)` 調整）——若單次 kernel 啟動中所有執行緒加總輸出的文字量超過緩衝區容量，較舊的輸出可能會被捨棄，這也是為何裝置端 `printf` 只建議用於除錯階段，正式程式碼應避免大量使用。

## 三、輸出順序沒有保證

由於 GPU 上數以千計的執行緒是平行執行的，**不同執行緒呼叫 `printf` 的輸出順序通常不會按照 `blockIdx`/`threadIdx` 的編號順序排列**——即使像本範例一樣只有 32（4 個區塊 × 8 個執行緒）次呼叫，實際印出的順序也取決於硬體排程細節，每次執行可能不盡相同。若需要除錯特定執行緒的行為，通常會在 `printf` 呼叫前加上條件判斷（例如 `if (blockIdx.x == 0 && threadIdx.x == 0)`），只讓特定一個或少數執行緒輸出，避免被大量交錯輸出淹沒而難以閱讀。

## 相關筆記

- [[CUDA125-SMP-0Intro-19-simpleAssert]]（同樣依賴裝置端輸出緩衝機制，assert失敗訊息的沖刷時機相同）
