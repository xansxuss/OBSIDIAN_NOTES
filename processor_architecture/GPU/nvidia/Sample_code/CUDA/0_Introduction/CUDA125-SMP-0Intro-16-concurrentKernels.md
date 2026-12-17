---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/concurrentKernels
source: cuda-samples-12.5/Samples/0_Introduction/concurrentKernels/concurrentKernels.cu
author: NVIDIA
published:
created: 2026-12-11
description: 多kernel並行執行範例，用cudaStreamWaitEvent讓一個stream等待其他多個stream的事件都完成，實作fan-in式跨stream依賴關係
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - ConcurrentKernels
  - cudaStreamWaitEvent
  - CrossStreamDependency
---

# 0_Introduction/concurrentKernels 原始碼解析

> 檔案：`concurrentKernels.cu`。示範多個 kernel 真正**並行（concurrent）執行**（而非只是記憶體傳輸與 kernel 重疊），並進一步示範 **`cudaStreamWaitEvent()`**——讓某一個 stream 的工作**等待其他多個 stream 的事件都完成**才開始執行，實作出「N 個獨立 kernel 並行跑完後，再做一個匯總（fan-in）運算」這種常見的依賴圖（dependency graph）模式。

## 一、用「空轉計時」kernel 製造可控的並行負載

```cuda
__global__ void clock_block(clock_t *d_o, clock_t clock_count) {
  unsigned int start_clock = (unsigned int)clock();
  clock_t clock_offset = 0;
  while (clock_offset < clock_count) {
    unsigned int end_clock = (unsigned int)clock();
    clock_offset = (clock_t)(end_clock - start_clock);  // 利用模運算處理計數器溢位
  }
  d_o[0] = clock_offset;
}
```
`clock_block` 不做任何有意義的計算，純粹用裝置內建的 `clock()` 函式（回傳目前 SM 的時脈計數器數值）忙碌等待，直到經過的時脈週期數達到 `clock_count` 才結束——這是一種**人造的、精確可控時長**的 kernel，方便用來測試/示範並行排程行為，而不需要真實演算法的不確定性干擾時間量測。程式碼註解特別解釋了 `end_clock - start_clock` 這個減法在計數器溢位（overflow）時，靠無號整數的模運算（modular arithmetic）特性仍能算出正確差值的原理，是撰寫裝置端計時邏輯時值得注意的細節。

## 二、關鍵機制——cudaStreamWaitEvent 實作 Fan-in 依賴

```cuda
for (int i = 0; i < nkernels; ++i) {
  clock_block<<<1, 1, 0, streams[i]>>>(&d_a[i], time_clocks);   // nkernels個獨立kernel，各自的stream
  cudaEventRecord(kernelEvent[i], streams[i]);                   // 各自stream中記錄一個事件
  cudaStreamWaitEvent(streams[nstreams - 1], kernelEvent[i], 0); // 讓「最後一個stream」等待這個事件
}

// 等前面nkernels個事件全部記錄完成後，才會真正開始執行：
sum<<<1, 32, 0, streams[nstreams - 1]>>>(d_a, nkernels);
cudaMemcpyAsync(a, d_a, sizeof(clock_t), cudaMemcpyDeviceToHost, streams[nstreams - 1]);
```
`cudaStreamWaitEvent(stream, event, flags)` 的作用：讓**指定的 stream** 中，接下來排入的所有工作，都必須等到**指定的事件**被觸發後才能開始執行——但這個等待是**非阻塞**的（不佔用 CPU，由 GPU 硬體排程器自行處理等待關係）。本範例對 `nkernels` 個獨立的 `clock_block` kernel，各自在獨立的 stream 中啟動（因此彼此之間能真正並行），每啟動一個就立刻在該 stream 中記錄一個事件（`kernelEvent[i]`），並讓**最後一個 stream**（`streams[nstreams-1]`）等待這個事件——重複 `nkernels` 次後，最後一個 stream 就同時被交付了「等待全部 N 個事件都完成」的依賴關係。這正是圖論中的 **fan-in（扇入）依賴模式**：N 個並行分支的結果匯流進一個後續步驟，`sum` kernel 必須確保所有 `clock_block` 都已完成後才能正確加總所有結果。

## 三、cg::sync 與 Cooperative Groups 的二元樹歸約

```cuda
__global__ void sum(clock_t *d_clocks, int N) {
  cg::thread_block cta = cg::this_thread_block();
  __shared__ clock_t s_clocks[32];
  clock_t my_sum = 0;
  for (int i = threadIdx.x; i < N; i += blockDim.x) my_sum += d_clocks[i];
  s_clocks[threadIdx.x] = my_sum;
  cg::sync(cta);
  for (int i = 16; i > 0; i /= 2) {
    if (threadIdx.x < i) s_clocks[threadIdx.x] += s_clocks[threadIdx.x + i];
    cg::sync(cta);
  }
  d_clocks[0] = s_clocks[0];
}
```
`sum` kernel 用單一 warp（32 執行緒）對 `nkernels` 筆結果做二元樹歸約，寫法與 [[CUDA125-SMP-0Intro-11-simpleCooperativeGroups]] 中的 `sumReduction` 幾乎一致（用 `cg::sync(cta)` 取代 `__syncthreads()`），可對照理解 Cooperative Groups API 在實際應用中如何與自訂 kernel 整合。

## 四、並行度上限——受限於硬體 SM 數量

程式碼在一開始會檢查 `deviceProp.concurrentKernels`，若裝置不支援並行 kernel 執行，所有 `clock_block` 呼叫會被迫序列化（`printf("CUDA kernel runs will be serialized\n")`）；即使支援，實際能同時並行的 kernel 數量也受限於裝置的 SM（Streaming Multiprocessor）數量與每個 kernel 佔用的資源量——若 `nkernels` 遠大於硬體可同時排程的數量，後面的 kernel 仍須排隊等待前面的 kernel 讓出資源，並非無限並行。範例最後會印出「理論序列執行時間」與「實際測得時間」的比較，直接量化出並行帶來的加速效果。

## 相關筆記

- [[CUDA125-SMP-0Intro-11-simpleCooperativeGroups]]
- [[CUDA125-SMP-0Intro-04-simpleStreams]]
