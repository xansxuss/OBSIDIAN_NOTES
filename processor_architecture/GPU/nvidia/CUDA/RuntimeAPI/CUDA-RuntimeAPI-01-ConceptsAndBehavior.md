---
title: CUDA Runtime API Ch1-5 - 核心概念與行為規範
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-runtime-api/index.html
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-07
description: Driver vs Runtime API 差異、記憶體複製與 Kernel 同步行為、Default Stream 語義（Legacy vs Per-Thread）、版本混用規則
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - runtime-api
  - driver-api
  - stream
  - synchronization
  - nvidia
---

# Ch1-5 - 核心概念與行為規範

## 1. Driver API vs Runtime API 差異

### 複雜度 vs 控制力

| 面向 | Runtime API | Driver API |
|------|-------------|------------|
| 初始化 | 隱式（自動） | 顯式（`cuInit()`, `cuCtxCreate()`...） |
| Context 管理 | 透明，使用 Primary Context | 完整控制 |
| Module 載入 | 啟動時全部載入，常駐記憶體 | 可動態載入/卸載 |
| Kernel launch 語法 | `<<<grid, block>>>` | `cuLaunchKernel()` 顯式設定 |
| 語言相依性 | 與 CUDA C++ 綁定 | 語言無關（只操作 cubin） |
| 適用情境 | 一般 CUDA 應用 | Plug-in 系統、Fine-grained 控制 |

### Context 管理規則

- Runtime API 使用 **Primary Context**：每個 process 每個 device 一個，reference-counted
- 多個 plugin 在同一 process 中會**共享** Primary Context
  - ⚠️ 其中一個呼叫 `cudaDeviceReset()` 會毀掉所有人的 context！
- 解法：用 Driver API 建立獨立 context，再搭配 Runtime API（如 cuBLAS、cuFFT）使用

```cpp
// 建立獨立 context 供 plugin 使用（Driver API）
CUcontext ctx;
cuCtxCreate(&ctx, 0, device);
cuCtxSetCurrent(ctx);
// 之後 Runtime API 會使用這個 context
cudaMalloc(...);
```

---

## 2. API 同步行為

### Memcpy 分類

**同步版（`cudaMemcpy`）：**

| 情境 | 行為 |
|------|------|
| Pageable Host → Device | stream sync 後開始複製；函式在資料進 staging 後返回（DMA 可能未完成） |
| Pinned Host → Device | 完全同步（相對於 Host） |
| Device → Host（任何類型） | 複製完成後才返回 |
| Device → Device | 無 host-side synchronization |
| Host → Host | 完全同步 |

**非同步版（`cudaMemcpyAsync`）：**

| 情境 | 行為 |
|------|------|
| Device ↔ Pageable Host | **可能**同步（若需 staging 到 pinned） |
| Host → Host | 完全同步 |
| 其他 | 完全非同步 |

> ⚠️ "Async" 是誤稱（misnomer）：實際行為取決於傳入參數

### Memset

- `cudaMemset`：非同步（相對 Host），除非目標為 Pinned Memory
- `cudaMemsetAsync`：永遠非同步

### Kernel Launch

- 永遠非同步（相對 Host）
- 詳見 [[CUDA-BestPractices-09-MemoryOptimizations]] 中的 Streams 並行傳輸範例

---

## 3. Stream 同步行為

### Default Stream 兩種模式

```bash
# 設定方式（nvcc 選項）
nvcc --default-stream per-thread  # per-thread mode
nvcc --default-stream legacy      # legacy mode（預設）
```

或在 include CUDA 標頭前定義巨集：
```cpp
#define CUDA_API_PER_THREAD_DEFAULT_STREAM
#include <cuda_runtime.h>
```

### Legacy Default Stream（預設）

- 與同一 CUcontext 中所有 **blocking** stream 同步
- 操作流程：
  1. Legacy stream 等待所有 blocking streams 完成
  2. 在 Legacy stream 中排隊操作
  3. 所有 blocking streams 等待 Legacy stream

```cpp
// 範例：k_2 在 legacy stream 中會阻塞等待 k_1，k_3 再等 k_2
k_1<<<1, 1, 0, s>>>();     // stream s
k_2<<<1, 1>>>();            // legacy stream（null stream）
k_3<<<1, 1, 0, s>>>();     // stream s：等待 k_2 完成
```

### Per-Thread Default Stream

- 每個 thread 有自己的 implicit stream，不與其他 stream 同步
- 效能更好，適合多執行緒 CUDA 程式碼
- 顯式 handle：`cudaStreamPerThread`

### 特殊 Stream Handle

| Handle 常數 | 意義 |
|------------|------|
| `cudaStreamLegacy` (= `CU_STREAM_LEGACY`) | 明確使用 Legacy Default Stream |
| `cudaStreamPerThread` (= `CU_STREAM_PER_THREAD`) | 明確使用 Per-Thread Default Stream |
| `0` / `NULL` | 根據編譯選項決定（Legacy 或 Per-Thread） |

### Non-Blocking Stream

```cpp
// 建立不與 legacy stream 同步的 stream
cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
```

---

## 4. Graph Object Thread Safety

CUDA Graph 相關物件（`cudaGraph_t`, `cudaGraphExec_t`）的執行緒安全：
- **不是執行緒安全的**：同一個 graph object 不應從多個執行緒同時修改
- 可在不同執行緒 **instantiate** 或 **execute** 不同的 graph instance
- 詳見 [[CUDA-RuntimeAPI-07-GraphManagement]]

---

## 5. 版本混用規則

從 CUDA 11.0 開始，每個 **Major 版本**更新 Runtime ABI：

```
cudaDeviceProp、cudaError_t 等結構體的 ABI 與 Major 版本綁定
→ 不同 Major 版本編譯的 .o 中這些 type 不可混用！
```

### Driver API 版本規則

- Driver API 函式有 `_v*` 後綴標記 ABI 版本
- 資源（IPC handle、memory、stream、event...）不應在不同 ABI 版本間傳遞

```cpp
// ✅ 正確：allocate/free 使用相同版本
cuMemAlloc_v2(&ptr, size);
cuMemFree_v2(ptr);           // 同版本

// ❌ 錯誤：混用版本
cuMemAlloc_v2(&ptr, size);
cuMemFree(ptr);              // 舊版本 → UB
```

### 安全原則

- 同一 device resource 的生命週期中，**不可任意切換 API 版本**
- Runtime API 與 Driver API 混用時，確認 `cuXxx_v2` 與 `cudaXxx` 的結構體相容性
