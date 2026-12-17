---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/simpleCallback
source: cuda-samples-12.5/Samples/0_Introduction/simpleCallback/simpleCallback.cu
author: NVIDIA
published:
created: 2026-12-11
description: 用cudaStreamAddCallback在GPU stream工作完成時自動觸發CPU回呼函式，結合多執行緒實作GPU完成後自動接續CPU後處理的事件驅動架構
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - cudaStreamAddCallback
  - EventDriven
  - MultiThread
---

# 0_Introduction/simpleCallback 原始碼解析

> 檔案：`simpleCallback.cu`。示範 CUDA 5.0 引入的 **`cudaStreamAddCallback()`**——讓 CPU 端註冊一個「回呼函式（callback）」，當指定 stream 中**先前排入的所有工作都完成**時，CUDA Runtime 會自動（在背景的 driver 執行緒上）呼叫這個函式，不需要 CPU 用輪詢（`cudaStreamQuery`）或阻塞等待（`cudaStreamSynchronize`）的方式主動檢查——是一種**事件驅動（event-driven）**式的 GPU 完成通知機制。

## 一、整體架構——三個階段的執行緒接力

```
launch（CPU執行緒A，每個workload各一條）
  → 配置資源、發派非同步GPU工作、註冊callback → 執行緒A結束，但GPU工作仍在背景跑
      ↓（GPU完成所有排入stream的工作後，由CUDA Runtime自動觸發）
myStreamCallback（Runtime內部執行緒）
  → 呼叫 cutStartThread() 產生新的CPU執行緒
      ↓
postprocess（CPU執行緒B，由callback觸發產生）
  → 驗證結果、釋放資源、通知主執行緒
```
範例对每個 `heterogeneous_workload`（代表一份獨立工作）都走過這三個階段：`launch()` 在自己的 CPU 執行緒中配置資源、發派非同步 GPU 操作（`cudaMemcpyAsync`→`incKernel`→`cudaMemcpyAsync`），接著呼叫 `cudaStreamAddCallback()` 註冊回呼，**然後這個 CPU 執行緒就結束了**（程式碼註解：「CPU thread end of life, GPU continues to process data...」）——不需要讓這條執行緒停留著等 GPU 做完。

## 二、cudaStreamAddCallback——核心機制

```cuda
checkCudaErrors(cudaMemcpyAsync(workload->d_data, workload->h_data, ..., workload->stream));
incKernel<<<grid, block, 0, workload->stream>>>(workload->d_data, N_elements_per_workload);
checkCudaErrors(cudaMemcpyAsync(workload->h_data, workload->d_data, ..., workload->stream));

// 註冊回呼：等這個stream裡「前面排的全部工作」都做完才觸發
cudaStreamAddCallback(workload->stream, myStreamCallback, workload, 0);
```
```cuda
void CUDART_CB myStreamCallback(cudaStream_t stream, cudaError_t status, void *data) {
  checkCudaErrors(status);               // 檢查GPU工作是否成功完成（而非出錯）
  cutStartThread(postprocess, data);      // 在回呼中產生新的CPU執行緒做後續處理
}
```
`cudaStreamAddCallback(stream, callback, userData, flags)` 把 `myStreamCallback` 這個函式註冊到 `workload->stream` 的工作佇列**末端**——行為上等同於在這個 stream 中又多排了一項工作，但這項「工作」的內容是「呼叫這個 CPU 端函式」而非 GPU 運算。`status` 參數讓回呼函式能知道前面的 stream 操作是否發生錯誤（而非假設永遠成功）。`CUDART_CB` 是一個呼叫慣例（calling convention）巨集，確保回呼函式簽章與 CUDA Runtime 內部呼叫它的方式相容（在 Windows 上展開為 `__stdcall` 等）。官方文件特別提醒：**回呼函式內部不能呼叫任何會阻塞或同步的 CUDA API**（例如 `cudaStreamSynchronize`、`cudaMemcpy` 同步版），因為回呼是在 CUDA driver 內部的背景執行緒上執行，若在裡面做阻塞呼叫可能造成死結——這也是為何本範例的回呼函式只做最輕量的事情（檢查狀態、啟動一個新執行緒），把真正的後處理工作丟給全新產生的 `postprocess` 執行緒去做，而不是直接在回呼函式裡面做。

## 三、Barrier——讓主執行緒知道所有 workload 都真正結束

```cuda
// postprocess最後：
cutIncrementBarrier(&thread_barrier);   // 遞增計數器，通知主執行緒這個workload已完成

// main() 中：
cutWaitForBarrier(&thread_barrier);     // 等候所有 N_workloads 個 barrier 遞增都發生
```
由於整個流程是多層執行緒接力（launch執行緒→callback→postprocess執行緒）、且數量多達 `N_workloads` 份，主執行緒需要一個明確的同步機制知道「全部都真正處理完成」，而非只是「全部都已經發派出去」——`thread_barrier` 這個計數型屏障（barrier）正是為此設計：每個 workload 的 `postprocess` 執行緒做完所有清理工作後才遞增計數器，主執行緒持續等待直到計數器達到 `N_workloads`。

## 四、與輪詢/阻塞等待方式的比較

| 等待GPU完成的方式 | CPU行為 | 適用情境 |
|---|---|---|
| `cudaStreamSynchronize()` | 阻塞等待，CPU閒置 | 簡單場合，CPU沒有其他事要做 |
| `cudaStreamQuery()` 輪詢（見 [[CUDA125-SMP-0Intro-03-asyncAPI]]） | CPU忙碌輪詢，持續佔用一個核心 | CPU有背景工作要做，但輪詢本身耗費CPU資源 |
| `cudaStreamAddCallback()` | CPU完全不等待，由Runtime主動通知 | CPU執行緒可以徹底釋放去做其他事，事件驅動架構（如本範例的多workload並行處理） |

callback 機制特別適合「CPU 需要管理大量平行進行中的 GPU 工作，且不希望為每個工作佔用一條持續等待的執行緒」的場合，是建構事件驅動式 GPU 工作管線（如推論伺服器、串流處理框架）的常見基礎機制。

## 相關筆記

- [[CUDA125-SMP-0Intro-03-asyncAPI]]（輪詢方式對照）
- [[CUDA125-SMP-0Intro-12-cudaOpenMP]]（多執行緒各管一張GPU的架構對照）
