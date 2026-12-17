---
title: CUDA Programming Guide 19 - Unified Memory Programming
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/index.html
author:
published:
created: 2026-11-07
description: CUDA Unified Memory：單一位址空間、自動遷移、Prefetch、Advise、效能調校
categorization: processor_architecture/GPU/nvidia
tags:
  - CUDA
  - UnifiedMemory
  - ManagedMemory
  - UVM
  - 記憶體管理
---

## 概覽

相關筆記：[[Unified_Memory_by_cuda]] · [[Simplifying_GPU_Application_Development_with_Heterogeneous_Memory_Management]] · [[Understanding_Memory_Management_on_Hardware-Coherent_Platforms]]

Unified Memory（UVM）提供 **Host + Device 共享的單一虛擬位址空間**，讓同一指標在 CPU 與 GPU 上皆可存取，系統自動在需要時遷移資料。

```
傳統方式：
  host alloc → cudaMalloc → cudaMemcpy(H2D) → kernel → cudaMemcpy(D2H) → 釋放

Unified Memory：
  cudaMallocManaged(&ptr, size) → kernel(ptr) → host 直接用 ptr
```

---

## 19.1 基本 API

```cpp
// 配置 Managed Memory
cudaError_t cudaMallocManaged(void** devPtr, size_t size,
                               unsigned int flags = cudaMemAttachGlobal);
// flags:
//   cudaMemAttachGlobal  → 所有 stream 皆可存取（預設）
//   cudaMemAttachHost    → 初始只在 host 存取

cudaFree(ptr);  // 與普通 device memory 相同

// 或宣告全域 managed 變數
__managed__ int g_counter;
```

---

## 19.2 程式設計模型

### 自動遷移（Page Fault）

- 存取頁（page）發生在哪個處理器，OS 就把那一頁遷移過去
- Kernel 啟動前自動同步（隱含 `cudaDeviceSynchronize`）不再需要
- **代價**：Page fault 有高延遲，不適合高頻率 scatter/gather

### 同步規則

```cpp
cudaMallocManaged(&data, size);
init_data(data, size);           // CPU 寫入

kernel<<<grid, block>>>(data);   // GPU 存取 → 自動遷移
cudaDeviceSynchronize();         // 等待 GPU 完成

use_result(data, size);          // CPU 讀取 → 自動遷移回來
```

---

## 19.3 Prefetch（主動預取）

避免 page fault 延遲，主動把記憶體遷移到目標裝置：

```cpp
// 預取到 GPU device 0
cudaMemPrefetchAsync(ptr, size, device, stream);

// 預取回 host
cudaMemPrefetchAsync(ptr, size, cudaCpuDeviceId, stream);
```

**使用時機**：已知接下來哪個處理器要存取，提前遷移可消除 page fault：

```cpp
// 在 kernel 啟動前預取到 GPU
cudaMemPrefetchAsync(data, size, device, stream);
kernel<<<grid, block, 0, stream>>>(data);

// 在 CPU 要讀取前預取回來
cudaStreamSynchronize(stream);
cudaMemPrefetchAsync(data, size, cudaCpuDeviceId, 0);
cudaDeviceSynchronize();
process_on_cpu(data, size);
```

---

## 19.4 MemAdvise（使用提示）

提示驅動如何管理記憶體，不強制遷移但影響策略：

```cpp
cudaMemAdvise(ptr, size, advice, device);
```

| Advice | 說明 |
|--------|------|
| `cudaMemAdviseSetReadMostly` | 資料多為唯讀，建立**複本**讓多處理器同時讀取 |
| `cudaMemAdviseUnsetReadMostly` | 取消上述 |
| `cudaMemAdviseSetPreferredLocation` | 偏好駐留位置（device 或 `cudaCpuDeviceId`） |
| `cudaMemAdviseUnsetPreferredLocation` | 取消上述 |
| `cudaMemAdviseSetAccessedBy` | 指定哪個處理器會存取，建立 direct mapping 減少遷移 |
| `cudaMemAdviseUnsetAccessedBy` | 取消上述 |

**常見組合**：

```cpp
// 唯讀的查表（所有 GPU 各有一份複本）
cudaMemAdvise(lookupTable, size, cudaMemAdviseSetReadMostly, 0);

// 偏好放在 GPU 0（寫入頻繁）
cudaMemAdvise(weights, size, cudaMemAdviseSetPreferredLocation, device0);

// CPU 只讀，建立直接映射（不遷移，直接遠端存取）
cudaMemAdvise(result, size, cudaMemAdviseSetAccessedBy, cudaCpuDeviceId);
```

---

## 19.5 硬體支援等級

| 等級 | 硬體 | 特性 |
|------|------|------|
| Level 0 | 不支援 | cudaMallocManaged 仍可用，但只支援 cudaMemAttachHost |
| Level 1 | 無 ATS | Page fault 驅動遷移，需 `cudaDeviceSynchronize` |
| Level 2 | 有 HW coherence（NVLink） | Host 可直接讀 GPU 記憶體（Zero copy DMA），高頻寬 |
| Level 3 | ATS（Address Translation Services） | Host 與 Device 完全對等存取，page fault 效能最佳 |

---

## 19.6 效能調校

### 避免 Page Fault 的策略

1. **Prefetch**：在切換存取端之前主動遷移
2. **MemAdvise ReadMostly**：唯讀資料不觸發遷移
3. **避免 CPU/GPU 交錯存取**：讓資料在一段時間內只在一端存取

### 與手動 cudaMemcpy 的比較

| 面向 | Unified Memory | 手動 cudaMemcpy |
|------|---------------|----------------|
| 程式複雜度 | 低 | 高 |
| 效能（有 Prefetch） | 接近手動 | 最佳 |
| 效能（無 Prefetch） | 有 page fault 代價 | 無 |
| 記憶體使用 | 可超過 GPU 顯存 | 受限於顯存 |
| 偵錯難度 | 低 | 高 |

相關筆記：[[unified-memory-vs-manual]]

---

## 19.7 Stream Ordered Memory Allocator（搭配 UVM）

```cpp
// 在 stream 上配置 managed memory
cudaMallocAsync(&ptr, size, stream);
cudaFreeAsync(ptr, stream);

// Memory Pool 重用
cudaMemPool_t pool;
cudaDeviceGetDefaultMemPool(&pool, device);
cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, ...);
```

---

## 注意事項

- Managed Memory 在 kernel 執行期間 **不能從 host 存取**（無 HW coherence 的系統）
- `__managed__` 全域變數在 static init 時初始化，可能在 CUDA 初始化前存取 → 需小心
- Multi-GPU 環境中，Managed Memory 預設在第一個 GPU 上，其他 GPU 遠端存取
