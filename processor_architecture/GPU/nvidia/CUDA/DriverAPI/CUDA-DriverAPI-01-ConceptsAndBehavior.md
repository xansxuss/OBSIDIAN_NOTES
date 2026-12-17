---
title: CUDA Driver API - 概念與行為規則
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-driver-api/index.html
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-08
description: Driver API 與 Runtime API 的差異、同步行為、Default Stream、Graph 執行緒安全與版本混用規則
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - driver-api
  - context
  - synchronization
  - default-stream
  - nvidia
---

# Driver API 概念與行為規則（Section 1–5）

> 對應 Runtime 版本：[[CUDA-RuntimeAPI-01-ConceptsAndBehavior]]；整體導覽：[[NVIDIA_CUDA_12.6.0_文件導覽]]

## 1. Driver API vs Runtime API

兩者功能高度重疊，多數情況可互換，差別在「控制粒度」。

| 面向 | Runtime API (`cuda*`) | Driver API (`cu*`) |
|------|----------------------|--------------------|
| 初始化 | 隱式（第一次呼叫時） | 顯式 `cuInit(0)` |
| Context | 自動使用 Primary Context | 自行 `cuCtxCreate` / `cuCtxSetCurrent` |
| Module 載入 | 啟動時自動載入全部 kernel，常駐至程式結束 | 手動 `cuModuleLoad*`，可只載入需要的、可動態卸載重載 |
| Kernel 啟動 | `<<<grid, block>>>` | `cuLaunchKernel` 明確傳入設定與參數 |
| 語言相依 | 需 nvcc 前端 | 只處理 cubin / PTX，與語言無關 |
| 檔頭 / 函式庫 | `cuda_runtime.h`、`libcudart` | `cuda.h`、`libcuda`（隨 driver 安裝） |

### Context 管理重點

- Runtime API 不公開 context 管理，執行緒的 context 決定方式：
  1. 若 Driver API 已讓某 context 成為該執行緒 current，Runtime 就用它
  2. 否則使用 **Primary Context**（每個 device 每個 process 一個，有 reference count，無參照時才銷毀）
- 同一 process 內所有 Runtime 使用者**共用** Primary Context。
- **外掛（plug-in）陷阱**：某外掛呼叫 `cudaDeviceReset()` 會毀掉共用 context，其他外掛隨即失效。
  解法：用 Driver API 自行建立並設為 current，再用 Runtime API 工作。
- 代價：每個 context 都會消耗裝置記憶體、額外 host thread，且 context 切換有效能成本。
- 與 cuBLAS、cuFFT 等 Runtime-based 函式庫混用時，這種 context 共用很重要。

---

## 2. API 同步行為

`Async` 後綴其實名不副實：實際是否阻塞取決於**參數**（例如 pageable 或 pinned）。
同步版本的 memcpy 走 default stream。任何 CUDA 呼叫都可能因內部資源競爭而阻塞，此行為未文件化，不可依賴。

### Memcpy（同步版）

| 傳輸方向 | 行為 |
|----------|------|
| Pageable Host → Device | 先做 stream sync；資料複製進 staging buffer 後即返回，DMA 可能尚未完成 |
| Pinned Host → Device | 對 host 同步 |
| Device → Host（pageable / pinned） | 複製完成才返回 |
| Device → Device | host 端不同步 |
| Host → Host | 完全同步 |

### Memcpy（Async 版）

- Device ↔ Pageable Host：**可能**對 host 同步（driver 需先 staging 到 pinned）
- Host → Host：完全同步
- 其他情況：應為完全非同步

### Memset 與 Kernel

- `Memset`：除目標是 pinned host memory 外，對 host 非同步；`Async` 版永遠非同步
- Kernel launch：對 host 一律非同步

---

## 3. Stream 同步行為

### Legacy Default Stream（預設）

- 隱式 stream，會與同一 `CUcontext` 內**所有 blocking stream** 同步（non-blocking stream 除外）
- 在 legacy stream 執行動作時：先等所有 blocking stream → 排入動作 → 所有 blocking stream 再等它

```cpp
k_1<<<1, 1, 0, s>>>();   // stream s
k_2<<<1, 1>>>();         // legacy stream：等 k_1
k_3<<<1, 1, 0, s>>>();   // stream s：等 k_2
```

- 建立不與 legacy 同步的 stream：`cudaStreamNonBlocking`（Driver API 為 `CU_STREAM_NON_BLOCKING`）
- 明確使用：`CU_STREAM_LEGACY`

### Per-Thread Default Stream

- 屬於「執行緒 × context」的隱式 stream，行為如同一般自建 stream（互不同步）
- **不是** non-blocking：與 legacy default stream 同時使用時仍會同步
- 明確使用：`CU_STREAM_PER_THREAD`
- 啟用方式（二選一）：
  - nvcc 選項 `--default-stream per-thread`
  - 在 include 任何 CUDA header 前定義 `CUDA_API_PER_THREAD_DEFAULT_STREAM`

---

## 4. Graph 物件執行緒安全

- `CUgraph` / `cudaGraph_t` **沒有內部同步**，不可多執行緒並行存取
- 看似唯讀的 `cuGraphClone`、`cuGraphInstantiate` 同樣要外部序列化
- 沒有任何 API 組合保證可對同一 graph 跨執行緒並行呼叫

---

## 5. 版本混用規則

1. **Runtime**：自 CUDA 11.0 起，每個 major 版本都會更動 ABI。`cudaDeviceProp` 或不透明 handle 不可在不同 major 版本編譯、卻連結進同一執行檔的函式間傳遞
2. **Driver API 的 per-function ABI**：以 `_v*` 後綴標示，struct 不可跨 ABI 版本傳遞
   （例如呼叫 `cuMemcpy2D_v2` 就必須用 `CUDA_MEMCPY2D_v2`，不能用 `_v1`）
3. **資源生命週期內不可混用版本**：IPC handle、記憶體、stream、context、event 皆然
   （用 `cuMemAlloc_v2` 配置就要用 `cuMemFree_v2` 釋放，不是 `cuMemFree`）

> 實務上 `cuda.h` 已用巨集把 `cuMemAlloc` 對應到 `cuMemAlloc_v2`；問題多出現在手動 `dlsym` 取符號時，改用 `cuGetProcAddress`（見 [[CUDA-DriverAPI-08-InteropAndMisc]]）。
