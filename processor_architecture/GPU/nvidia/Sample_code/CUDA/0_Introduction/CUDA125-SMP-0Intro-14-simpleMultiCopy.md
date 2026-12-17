---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/simpleMultiCopy
source: cuda-samples-12.5/Samples/0_Introduction/simpleMultiCopy/simpleMultiCopy.cu
author: NVIDIA
published:
created: 2026-12-11
description: 以pipeline方式交錯enqueue上傳/kernel/下載三種操作到多個stream，實測並量化kernel執行與資料傳輸重疊帶來的加速效果
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - CUDAStream
  - Pipeline
  - Benchmarking
---

# 0_Introduction/simpleMultiCopy 原始碼解析

> 檔案：`simpleMultiCopy.cu`。在 [[CUDA125-SMP-0Intro-04-simpleStreams]] 「多 stream 重疊」概念的基礎上，進一步示範**用管線化（pipeline）方式交錯排入**上傳／kernel／下載三種操作，並**實測量化**重疊帶來的加速效果——程式會印出「完全序列化」vs.「用 N 個 stream 重疊」兩種執行方式的實際時間與理論極限，是理解 CUDA 非同步重疊效益最直接的量化範例。

## 一、理論上限的三種計算——決定重疊能帶來多少加速

```cuda
printf("No overlap at all (transfer-kernel-transfer): %f ms \n",
       memcpy_h2d_time + memcpy_d2h_time + kernel_time);
printf("Compute can overlap with one transfer: %f ms\n",
       max((memcpy_h2d_time + memcpy_d2h_time), kernel_time));
printf("Compute can overlap with both data transfers: %f ms\n",
       max(max(memcpy_h2d_time, memcpy_d2h_time), kernel_time));
```
範例先各自獨立量測「純上傳」「純下載」「純 kernel 執行」三者各自花費的時間，再推算三種理論情境：(1) **完全不重疊**——三個步驟依序相加；(2) **運算與其中一次傳輸重疊**（取決於硬體是否支援 `deviceProp.deviceOverlap`）——時間取「傳輸總和」與「kernel 時間」兩者較大值；(3) **運算與兩次傳輸都重疊**（需要 `deviceProp.asyncEngineCount > 1`，代表裝置具備兩個獨立的 DMA copy engine，可以同時進行上傳與下載）——時間取三者中最大值。這組理論推算提供了一個「重疊最好能到多快」的上限基準，之後再與**實際測得**的管線化執行時間對照，驗證理論與實務的落差。

## 二、Pipeline 的核心——交錯 enqueue 三種操作

```cuda
for (int i = 0; i < nreps; ++i) {
  int next_stream = (current_stream + 1) % streams_used;

  cudaEventSynchronize(cycleDone[next_stream]);  // 確保要複用的stream資源已空出

  incKernel<<<grid, block, 0, stream[current_stream]>>>(
      d_data_out[current_stream], d_data_in[current_stream], N, inner_reps);  // 處理「目前」這份資料

  cudaMemcpyAsync(d_data_in[next_stream], h_data_in[next_stream], memsize,
                  cudaMemcpyHostToDevice, stream[next_stream]);  // 同時上傳「下一份」資料

  cudaMemcpyAsync(h_data_out[current_stream], d_data_out[current_stream], memsize,
                  cudaMemcpyDeviceToHost, stream[current_stream]);  // 同時下載「目前」已處理完的結果

  cudaEventRecord(cycleDone[current_stream], stream[current_stream]);
  current_stream = next_stream;
}
```
這是典型的**軟體管線化（software pipelining）**模式，刻意把「enqueue 下一輪要用的上傳」與「enqueue 這一輪的 kernel／下載」安排在同一次迴圈身體中、用不同的 `stream[]` 編號分散到不同 stream——因為不同 stream 之間可以被硬體排程器自由交錯/並行執行，這樣的 enqueue 順序讓「上傳第 N+1 份資料」有機會與「運算第 N 份資料」同時發生，形成像生產線一樣的連續重疊效果，而非每輪都乖乖等「上傳→運算→下載」依序跑完才進入下一輪。`STREAM_COUNT` 控制總共輪替使用幾個 stream——程式碼主體分別以 `streams_used = 1`（等同完全序列化，因為只有一個 stream，操作必須依序執行）與 `streams_used = STREAM_COUNT`（多 stream 重疊）各跑一次 `processWithStreams()`，兩者耗時的差距即為重疊帶來的實際加速量。

## 三、程式碼註解中的重要警語——enqueue 順序本身會影響重疊效果

> "All memory commands are processed in the order they are issued, independent of the stream they are enqueued in. Hence the pattern by which the copy and kernel commands are enqueued in the stream has an influence on the achieved overlap."

這段官方註解點出一個容易被忽略的細節：雖然不同 stream 之間的執行順序沒有保證（可以自由交錯），但**CPU 端呼叫 CUDA API 把命令放進佇列的這個動作本身，是嚴格按照程式碼撰寫順序依序發生的**——因此即使目標是讓 kernel 與傳輸重疊，實際上「先寫哪一行程式碼、後寫哪一行」仍會影響硬體排程器收到命令的先後次序，進而影響它能夠利用的重疊空間。這也是為何本範例的 `processWithStreams()` 特意把 kernel 呼叫放在兩次 `cudaMemcpyAsync` 之前（而非隨意排列）——這是經過設計、能讓重疊效果最大化的 enqueue 順序。

## 相關筆記

- [[CUDA125-SMP-0Intro-04-simpleStreams]]
- [[CUDA125-SMP-0Intro-03-asyncAPI]]
