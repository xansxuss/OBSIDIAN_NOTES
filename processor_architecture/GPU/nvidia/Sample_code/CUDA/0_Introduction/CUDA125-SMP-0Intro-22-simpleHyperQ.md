---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/simpleHyperQ
source: cuda-samples-12.5/Samples/0_Introduction/simpleHyperQ/simpleHyperQ.cu
author: NVIDIA
published:
created: 2026-12-11
description: 示範HyperQ硬體特性(Compute Capability 3.5+)如何避免不同stream間kernel的false dependency，交替排入kernel_A/kernel_B對比序列化與並行時間
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - HyperQ
  - FalseDependency
  - ConcurrentKernels
---

# 0_Introduction/simpleHyperQ 原始碼解析

> 檔案：`simpleHyperQ.cu`。示範 **HyperQ**（Compute Capability 3.5 起，Kepler GK110 架構引入的硬體特性）如何解決不同 stream 之間的**偽依賴（false dependency）**問題——是 [[CUDA125-SMP-0Intro-16-concurrentKernels]] 多 stream 並行概念的硬體限制補充說明：並非所有 GPU 架構都能真正做到任意數量 stream 間的自由並行。

## 一、問題背景——沒有 HyperQ 的硬體限制

> 官方註解：「Devices without HyperQ will run a maximum of two kernels at a time (one kernel_A and one kernel_B). Devices with HyperQ will run up to 32 kernels simultaneously.」

在 HyperQ 出現之前，GPU 硬體只有**單一條**實體工作佇列（hardware work queue）負責接收所有 stream 的命令——即使程式邏輯上把工作分散到多個不同的 `cudaStream_t`，這些命令最終仍會被序列化進同一條硬體佇列中，若佇列前方卡著一個尚未完成、且後面接著排了屬於不同 stream 的工作，即使這些工作彼此邏輯上毫無相依性，也必須等前面的完成才能被取出執行——這就是「偽依賴」：依賴關係並非演算法本身需要，而是硬體佇列結構造成的人為限制。HyperQ 引入了**多條**實體硬體佇列（最多32條），讓不同 stream 的命令能被分別排入不同的實體佇列，徹底消除這種偽依賴，讓多達 32 個 kernel 能真正同時排程執行。

## 二、交替排入 kernel_A / kernel_B——刻意設計出會暴露偽依賴的模式

```cuda
for (int i = 0; i < nstreams; ++i) {
  kernel_A<<<1, 1, 0, streams[i]>>>(&d_a[2 * i], time_clocks);
  kernel_B<<<1, 1, 0, streams[i]>>>(&d_a[2 * i + 1], time_clocks);
}
```
```cuda
// kernel_A 與 kernel_B 內容完全相同（都只是呼叫 clock_block 空轉特定時脈週期數），
// 刻意拆成兩個「不同名字」的kernel，是為了在效能分析工具（如Nsight Systems）的時間軸上，
// 方便肉眼辨識「哪些是kernel_A、哪些是kernel_B」，藉此觀察硬體排程的實際行為模式。
```
官方註解說明了一個分析技巧：`kernel_A` 與 `kernel_B` 的程式邏輯完全一樣（都只是呼叫同一個 `clock_block()` 空轉），刻意取兩個不同名字單純是為了讓效能剖析工具的時間軸視覺化畫面中，能清楚分辨執行順序——在「每個 stream 各自先 A 後 B」的排法下，若硬體支援 HyperQ，應該能觀察到**多個 stream 的 A 與 B 交錯並行執行**；若不支援，則會看到類似「所有stream的A先排隊執行完，B才能開始」或類似受限模式的時間軸。

## 三、三種理論時間的對照——量化偽依賴的代價

```cuda
printf("Expected time for serial execution of %d sets of kernels is between approx. %.3fs and %.3fs\n",
       nstreams, (nstreams + 1) * kernel_time / 1000.0f, 2 * nstreams * kernel_time / 1000.0f);
printf("Expected time for fully concurrent execution of %d sets of kernels is approx. %.3fs\n",
       nstreams, 2 * kernel_time / 1000.0f);
printf("Measured time for sample = %.3fs\n", elapsed_time / 1000.0f);
```
程式印出三個數字供對照：(1) **完全序列化**的理論時間範圍（若硬體完全無法並行，`2 * nstreams` 個 kernel 依序跑完）；(2) **完全並行**的理論時間（若硬體能讓所有 kernel 同時執行，理論上只需要單一個 kernel 的執行時間 `2 * kernel_time`，這個 `×2` 是因為每個 stream 內 A 必須先於 B 完成，即使跨 stream 完全並行，單一 stream 內的 A→B 依賴仍然存在）；(3) **實際測得**的時間——比較這三個數字，就能直接判斷目前這張裝置的 HyperQ 支援程度（或其他排程限制）落在哪個區間。

## 四、與 concurrentKernels 的差異

[[CUDA125-SMP-0Intro-16-concurrentKernels]] 著重示範**如何用 `cudaStreamWaitEvent` 建構跨 stream 的依賴關係**（fan-in模式）；本範例則著重**驗證硬體本身能否真正並行執行多個彼此無依賴的 stream**——兩篇合觀：前者教你如何控制 stream 之間「應該有」的依賴，後者提醒你注意硬體限制可能造成「不應該有卻意外存在」的偽依賴，是撰寫多 stream 程式時兩個互補的考量面向。

## 相關筆記

- [[CUDA125-SMP-0Intro-16-concurrentKernels]]
- [[CUDA125-SMP-0Intro-21-clock]]（clock_block 空轉計時手法相同）
