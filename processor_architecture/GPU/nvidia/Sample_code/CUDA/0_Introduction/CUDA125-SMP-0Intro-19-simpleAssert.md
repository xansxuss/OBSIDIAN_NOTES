---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/simpleAssert
source: cuda-samples-12.5/Samples/0_Introduction/simpleAssert/simpleAssert.cu
author: NVIDIA
published:
created: 2026-12-11
description: 示範device端assert()的使用，kernel內assert失敗會印出執行緒座標並讓cudaDeviceSynchronize回傳cudaErrorAssert
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - DeviceAssert
  - Debugging
  - cudaErrorAssert
---

# 0_Introduction/simpleAssert 原始碼解析

> 檔案：`simpleAssert.cu`。示範 CUDA kernel 內可直接使用標準 C `assert()` 巨集（`<cassert>`），示範其在裝置端的行為與主機端 C/C++ assert 的異同——這是除錯 kernel 內部條件假設最直接的工具，不需要額外撰寫錯誤回傳碼或額外的裝置記憶體來記錄錯誤狀態。

## 一、Kernel 中使用 assert——與一般 C 寫法完全相同

```cuda
__global__ void testKernel(int N) {
  int gtid = blockIdx.x * blockDim.x + threadIdx.x;
  assert(gtid < N);
}
```
```cuda
dim3 dimGrid(2);       // Nblocks = 2
dim3 dimBlock(32);     // Nthreads = 32
testKernel<<<dimGrid, dimBlock>>>(60);   // N = 60，但 2*32 = 64 個執行緒
```
`assert(gtid < N)` 的語意與主機端 C 標準函式庫完全相同：條件為真則什麼都不做，條件為假則觸發失敗訊息。本範例刻意讓啟動的總執行緒數（`2 × 32 = 64`）大於傳入的 `N`（`60`），因此全域索引 `gtid` 為 60～63 的那 4 個執行緒會讓 `assert(gtid < N)` 失敗——這是刻意設計來**示範**失敗情境，而非程式缺陷。

## 二、Assert 失敗的行為——印出執行緒座標並中止該執行緒

裝置端 `assert()` 失敗時，CUDA Runtime 會自動印出類似以下格式的診斷訊息（透過裝置端的 `printf` 緩衝區機制）：
```
simpleAssert.cu:34: void testKernel(int): block: [1,0,0], thread: [28,0,0] Assertion `gtid < N` failed.
```
訊息中會明確標示**是哪一個區塊（block）、哪一個執行緒（thread）**觸發了這個失敗（三維座標），以及失敗的原始碼位置與斷言式本身的文字——這讓除錯平行程式時能精確定位「究竟是哪個執行緒的資料或索引計算出錯」，相較序列程式的 assert 只需要印出單一執行脈絡，裝置端的座標資訊在平行除錯時格外重要。斷言失敗的執行緒本身會被中止，但**同一個 kernel 中其他未觸發斷言失敗的執行緒仍會繼續正常執行完畢**。

## 三、cudaDeviceSynchronize 的回傳值——cudaErrorAssert

```cuda
testKernel<<<dimGrid, dimBlock>>>(60);
error = cudaDeviceSynchronize();   // 這裡才會真正偵測到assert失敗

if (error == cudaErrorAssert) {
  // 這代表「至少有一個執行緒assert失敗」
}
```
由於 kernel 啟動本身是非同步的，assert 失敗這個事件要等到 CPU 端真正**同步**（`cudaDeviceSynchronize()`，或之後任何會隱性同步的 API）時才會被偵測到並回報——此時 `cudaDeviceSynchronize()` 不會回傳 `cudaSuccess`，而是回傳專屬的 **`cudaErrorAssert`** 錯誤碼，讓程式能明確分辨「這次失敗是因為裝置端斷言觸發」而非其他類型的執行期錯誤（記憶體存取違規、非法指令等）。程式碼註解特別提到：呼叫 `cudaDeviceSynchronize()` 的動作本身也會把裝置端 `printf`／assert 的訊息緩衝區「沖刷（flush）」出來顯示在主控台上（即程式碼中 `-- Begin assert output` 與 `-- End assert output` 之間的輸出）。

## 四、使用時機與限制

裝置端 `assert()` 主要用於**開發與除錯階段**驗證 kernel 內部的不變量（invariant）假設（例如陣列索引確實在合法範圍、某個前置條件確實成立）；由於 assert 檢查本身在每次執行都會產生額外的條件判斷與（失敗時的）記憶體寫入開銷，正式發布（release）版本的高效能程式碼通常會透過定義 `NDEBUG` 巨集來完全關閉 assert 檢查（此為標準 C `<cassert>` 的行為，CUDA 裝置端 assert 同樣遵循這個慣例）。對應的 nvrtc（執行期編譯）版本 `simpleAssert_nvrtc` 示範同樣的機制在 NVRTC 編譯的 kernel 中如何運作，將於後續批次整理。

## 相關筆記

- [[CUDA125-SMP-0Intro-01-vectorAdd]]（標準錯誤檢查慣例對照：主機端用`cudaError_t`回傳碼，裝置端用assert）
