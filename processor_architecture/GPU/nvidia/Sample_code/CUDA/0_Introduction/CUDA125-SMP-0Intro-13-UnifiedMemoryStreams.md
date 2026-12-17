---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/UnifiedMemoryStreams
source: cuda-samples-12.5/Samples/0_Introduction/UnifiedMemoryStreams/UnifiedMemoryStreams.cu
author: NVIDIA
published:
created: 2026-12-11
description: Unified Memory搭配多stream的進階用法，用cudaStreamAttachMemAsync將managed記憶體動態歸屬給特定stream或host，依任務大小動態決定CPU或GPU(cuBLAS)執行
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - UnifiedMemory
  - cudaStreamAttachMemAsync
  - cuBLAS
  - HeterogeneousScheduling
---

# 0_Introduction/UnifiedMemoryStreams 原始碼解析

> 檔案：`UnifiedMemoryStreams.cu`。示範 **Unified Memory（`cudaMallocManaged`）搭配多 stream** 的進階用法——不同於單純用 Unified Memory 省去手動 `cudaMemcpy`，本範例進一步示範如何用 `cudaStreamAttachMemAsync()` 精細控制一塊 managed 記憶體在某個時間點究竟歸屬於「host 可存取」還是「某個特定 stream 專屬」，並根據任務規模**動態決定該任務要在 CPU 還是 GPU（透過 cuBLAS）上執行**，是異質運算排程（heterogeneous scheduling）的教學範例。

## 一、Task 結構——每個任務一份獨立的 Unified Memory

```cuda
template <typename T>
struct Task {
  unsigned int size, id;
  T *data, *result, *vector;      // 全部用 cudaMallocManaged 配置，CPU/GPU 皆可直接存取同一指標

  void allocate(const unsigned int s, const unsigned int unique_id) {
    cudaMallocManaged(&data, sizeof(T) * size * size);
    cudaMallocManaged(&result, sizeof(T) * size);
    cudaMallocManaged(&vector, sizeof(T) * size);
    cudaDeviceSynchronize();
    for (...) data[i] = drand48();   // 直接用一般C++寫入，不需要cudaMemcpy
  }
};
```
每個 `Task` 物件代表一次 DGEMV（矩陣-向量乘法）運算，`data`／`result`／`vector` 全部用 `cudaMallocManaged()` 配置——這代表同一個指標在 CPU 端程式碼（如 `for` 迴圈直接賦值 `data[i] = drand48()`）與之後的 GPU kernel／cuBLAS 呼叫中都能直接使用，底層由 CUDA Unified Memory 系統自動處理分頁遷移（page migration），不需要任何顯式 `cudaMemcpy`。

## 二、依任務大小動態決定 CPU 或 GPU 執行

```cuda
void execute(Task<T> &t, cublasHandle_t *handle, cudaStream_t *stream, int tid) {
  if (t.size < 100) {
    // 任務小 → 交給 CPU 直接算（gemv 是自行實作的CPU端矩陣-向量乘法函式）
    cudaStreamAttachMemAsync(stream[0], t.data, 0, cudaMemAttachHost);
    cudaStreamAttachMemAsync(stream[0], t.vector, 0, cudaMemAttachHost);
    cudaStreamAttachMemAsync(stream[0], t.result, 0, cudaMemAttachHost);
    cudaStreamSynchronize(stream[0]);
    gemv(t.size, t.size, 1.0, t.data, t.vector, 0.0, t.result);   // 純CPU計算
  } else {
    // 任務大 → 交給 GPU 用 cuBLAS 算
    cublasSetStream(handle[tid + 1], stream[tid + 1]);
    cudaStreamAttachMemAsync(stream[tid + 1], t.data, 0, cudaMemAttachSingle);
    cudaStreamAttachMemAsync(stream[tid + 1], t.vector, 0, cudaMemAttachSingle);
    cudaStreamAttachMemAsync(stream[tid + 1], t.result, 0, cudaMemAttachSingle);
    cublasDgemv(handle[tid + 1], CUBLAS_OP_N, t.size, t.size, &one, t.data, t.size, t.vector, 1, &zero, t.result, 1);
  }
}
```
這是整個範例的核心教學主題：**根據問題規模動態選擇最適合的運算裝置**——小矩陣（`size < 100`）在 CPU 上直接算可能比把資料搬上 GPU、啟動 kernel、再搬回來的額外開銷還划算；大矩陣則交給 GPU（透過 cuBLAS 函式庫的 `cublasDgemv`）運算以利用其平行吞吐量優勢。兩個分支都呼叫 `cudaStreamAttachMemAsync()`，差別在傳入的旗標。

## 三、cudaStreamAttachMemAsync——Unified Memory 的歸屬權精細控制

```cuda
cudaStreamAttachMemAsync(stream[0], t.data, 0, cudaMemAttachHost);     // CPU要用：歸屬host
cudaStreamAttachMemAsync(stream[tid+1], t.data, 0, cudaMemAttachSingle); // GPU要用：歸屬特定stream
```
在多 GPU / 多 stream 情境下，Unified Memory 系統需要知道「這塊 managed 記憶體目前打算被誰存取」才能做出正確的遷移/快取決策：
- **`cudaMemAttachHost`**：告知系統這塊記憶體接下來要被 **CPU 存取**，即使此時 GPU 仍在執行其他 kernel，CPU 也能安全地讀寫它（若不先這樣標記，直接讓 CPU 存取一塊可能正被 GPU 併發存取的 managed 記憶體，在部分架構上會造成未定義行為或效能懲罰）。
- **`cudaMemAttachSingle`**：告知系統這塊記憶體接下來只會被**某一個特定 stream**（第一個參數指定）中的 GPU 操作存取，讓運行時能針對該 stream 做更精準的預取/遷移最佳化，也允許該記憶體同時間安全地被其他 stream 的 CPU 端操作使用（因為已明確劃定歸屬範圍）。
- 兩種呼叫都是**非同步**的（函式名稱的 `Async` 字尾），因此在 CPU 分支中特別呼叫 `cudaStreamSynchronize(stream[0])` 確保「歸屬權轉移」這個動作真正完成後，CPU 才開始讀寫該記憶體（否則可能在轉移完成前就存取，產生與 GPU 端的競爭）；GPU 分支則不需要額外同步，因為後續的 `cublasDgemv` 呼叫本身就是排入同一個 stream，會自然在歸屬轉移之後才執行。

## 四、PTHREADS 與單執行緒兩種排程模式

程式碼透過 `#ifdef USE_PTHREADS` 提供兩種幾乎相同邏輯的實作：一種用 POSIX threads 讓每個 CPU 執行緒各自處理一部分任務列表（每個執行緒對應專屬的 `stream[tid+1]`／`handle[tid+1]`），另一種用單一主執行緒依序走訪任務列表——這與 [[CUDA125-SMP-0Intro-12-cudaOpenMP]] 「多執行緒各自控制一張裝置」的精神類似，但此處多執行緒／多 stream 的分工依據是**任務佇列**而非「每個執行緒固定對應一張裝置」，更接近工作竊取（work-stealing）式的排程器雛型。

## 相關筆記

- [[CUDA125-SMP-0Intro-06-simpleZeroCopy]]（Unified Memory 概念基礎）
- [[CUDA125-SMP-0Intro-12-cudaOpenMP]]
