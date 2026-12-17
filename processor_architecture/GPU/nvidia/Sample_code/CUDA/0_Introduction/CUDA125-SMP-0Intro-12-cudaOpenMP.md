---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/cudaOpenMP
source: cuda-samples-12.5/Samples/0_Introduction/cudaOpenMP/cudaOpenMP.cu
author: NVIDIA
published:
created: 2026-12-11
description: 用OpenMP產生多個CPU執行緒各自控制一張GPU，示範多執行緒多GPU架構中每個執行緒需各自cudaSetDevice與context概念
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - OpenMP
  - MultiGPU
  - MultiThread
---

# 0_Introduction/cudaOpenMP 原始碼解析

> 檔案：`cudaOpenMP.cu`。示範用 **OpenMP** 在 CPU 端產生多個執行緒，每個執行緒各自控制一張 GPU——與 [[CUDA125-SMP-0Intro-08-simpleMultiGPU]] 用「單一 CPU 執行緒、迴圈依序切換裝置」的模式不同，本範例是**每個 GPU 配一個獨立的 CPU 執行緒**，更貼近真實多 GPU 生產環境常見的架構（例如多行程/多執行緒伺服器，每個 worker 負責一張卡）。

## 一、OpenMP 平行區塊——每個執行緒各自綁定一張裝置

```cuda
omp_set_num_threads(num_gpus);  // 建立與GPU數量相同的CPU執行緒數
#pragma omp parallel
{
  unsigned int cpu_thread_id = omp_get_thread_num();   // 這個CPU執行緒的編號
  unsigned int num_cpu_threads = omp_get_num_threads();

  cudaSetDevice(cpu_thread_id % num_gpus);  // 關鍵：每個執行緒各自綁定一張GPU
  int gpu_id = -1;
  cudaGetDevice(&gpu_id);  // 驗證真的綁定成功

  int *sub_a = a + cpu_thread_id * n / num_cpu_threads;  // 這個執行緒負責的資料區段
  ...
}
```
`#pragma omp parallel` 是 OpenMP 最基本的平行化指令，進入這個區塊後，程式碼會被**所有** OpenMP 執行緒各自執行一份（而非只執行一次），每個執行緒透過 `omp_get_thread_num()` 取得自己的編號。`cudaSetDevice(cpu_thread_id % num_gpus)` 是整支範例的核心：每個 CPU 執行緒各自呼叫一次 `cudaSetDevice`，把**自己這個 CPU 執行緒**綁定到對應編號的 GPU 上——用 `% num_gpus` 取餘數的寫法，讓程式碼也能優雅處理「CPU 執行緒數多於 GPU 數量」的情境（多個執行緒共用同一張卡，各自在該卡上配置資源、各自排入工作）。程式碼註解特別提醒：`cudaSetDevice` 綁定的對象是**呼叫它的那個執行緒**，而非整個行程——這與 [[CUDA125-SMP-0Intro-08-simpleMultiGPU]] 中「單一執行緒依序切換」的本質差異在於：本範例中**多個執行緒可以同時各自在不同裝置上運算**，天生具備真正的多執行緒平行性（作業系統排程器可以把這些 CPU 執行緒分配到不同實體核心上同時執行），而非單一執行緒邏輯上的循序發派。

## 二、每個 CPU 執行緒內——標準的裝置記憶體生命週期

```cuda
int *d_a = 0;
cudaMalloc((void **)&d_a, nbytes_per_kernel);
cudaMemset(d_a, 0, nbytes_per_kernel);
cudaMemcpy(d_a, sub_a, nbytes_per_kernel, cudaMemcpyHostToDevice);
kernelAddConstant<<<gpu_blocks, gpu_threads>>>(d_a, b);
cudaMemcpy(sub_a, d_a, nbytes_per_kernel, cudaMemcpyDeviceToHost);
cudaFree(d_a);
```
每個 OpenMP 執行緒內部，仍然遵循 [[CUDA125-SMP-0Intro-01-vectorAdd]] 介紹過的標準 Runtime API 生命週期（配置→複製→啟動→複製回→釋放），差異只在於：這整套流程是在 `cudaSetDevice()` 綁定過的、**該執行緒專屬**的裝置 context 中執行；`a` 這個主機端陣列則先用簡單的指標算術（`a + cpu_thread_id * n / num_cpu_threads`）切出每個執行緒該負責的區段，再各自獨立處理。

## 三、OpenMP 執行緒局部性（thread-local）與 CUDA context 的對應

程式碼註解提到：「`omp parallel` 範圍內宣告的變數都是各執行緒獨立的區域變數（local to each CPU thread）」——這點對 CUDA 程式設計特別重要，因為每個 CPU 執行緒第一次呼叫 CUDA API 時，CUDA Runtime 會在背後為「這個執行緒 × 這張裝置」的組合自動建立一個獨立的 context；`d_a`（裝置指標）、`gpu_id` 等變數既然宣告在 `omp parallel` 區塊內，自然也是每個執行緒各自獨立的一份，不會互相覆寫或產生競爭——這是撰寫「多執行緒、每執行緒各管一張卡」架構時的基本正確性保證：只要每個執行緒嚴格只操作自己 `cudaSetDevice()` 綁定過的那張卡、且裝置相關指標變數不跨執行緒共享，就不需要額外的鎖或同步機制。

## 四、與 simpleMultiGPU 的架構取捨比較

| | simpleMultiGPU | cudaOpenMP |
|---|---|---|
| CPU 執行緒數 | 1 | 與 GPU 數相同（或更多） |
| 平行來源 | 非同步 stream + 延後同步 | 真正的 OS 層級多執行緒並行 |
| 適用情境 | CPU 端邏輯簡單、資源統一管理 | 每張卡的處理邏輯複雜、需要獨立的錯誤處理/控制流程 |
| 依賴項 | 僅 CUDA Runtime | 需要支援 OpenMP 2.0 以上的編譯器 |

兩種架構都能達到多 GPU 平行的效果，選擇哪一種通常取決於既有程式的 CPU 端架構是否已經是多執行緒設計，而非效能本質上的差異。

## 相關筆記

- [[CUDA125-SMP-0Intro-08-simpleMultiGPU]]
- [[CUDA125-SMP-0Intro-01-vectorAdd]]
