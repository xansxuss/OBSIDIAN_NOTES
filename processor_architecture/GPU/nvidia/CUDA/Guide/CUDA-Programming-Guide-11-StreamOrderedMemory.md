---
title: Stream Ordered Memory Allocator（Ch11）
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/index.html#stream-ordered-memory-allocator
author: NVIDIA
published: 2024-08-01
created: 2026-11-07
description: cudaMallocAsync/cudaFreeAsync 以 Stream 排序語義進行非同步記憶體管理，降低 cudaMalloc/Free 的隱式同步開銷。
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - memory-pool
  - cudaMallocAsync
  - stream-ordered
  - performance
---

## 核心問題

傳統 `cudaMalloc` / `cudaFree` 會**隱式同步所有 Stream**，導致效能瓶頸。
**Stream Ordered Memory Allocator** 允許 allocation/deallocation 與其他工作以 **Stream 排序語義** 交錯執行，不必全域同步。

## 查詢支援

```cpp
int deviceSupportsMemoryPools = 0;
cudaDriverGetVersion(&driverVersion);
if (driverVersion >= 11020) {
    cudaDeviceGetAttribute(&deviceSupportsMemoryPools,
                           cudaDevAttrMemoryPoolsSupported, device);
}
```

## 核心 API

### 基本模式：同一個 Stream 內 alloc/use/free

```cpp
void *ptr;
size_t size = 512;

// 非同步 alloc（ptr 值立即可用於排程後續工作）
cudaMallocAsync(&ptr, size, cudaStreamPerThread);

// 使用
kernel<<<..., cudaStreamPerThread>>>(ptr, ...);

// 非同步 free（不需 CPU 同步）
cudaFreeAsync(ptr, cudaStreamPerThread);
```

### 跨 Stream 使用

```cpp
cudaMallocAsync(&ptr, size, stream1);
cudaEventRecord(event1, stream1);

// stream2 必須等 alloc 完成
cudaStreamWaitEvent(stream2, event1);
kernel<<<..., stream2>>>(ptr, ...);
cudaEventRecord(event2, stream2);

// stream3 等 stream2 用完才 free
cudaStreamWaitEvent(stream3, event2);
cudaFreeAsync(ptr, stream3);
```

### 混用 `cudaMalloc` 與 `cudaFreeAsync`

```cpp
cudaMalloc(&ptr, size);              // 同步 alloc
kernel<<<..., stream>>>(ptr, ...);
cudaFreeAsync(ptr, stream);          // 非同步 free ✓
```

反向（cudaMallocAsync + cudaFree）需要先同步：
```cpp
cudaMallocAsync(&ptr, size, stream);
kernel<<<..., stream>>>(ptr, ...);
cudaStreamSynchronize(stream);       // 必須！
cudaFree(ptr);                       // 同步 free
```

## Memory Pool（`cudaMemPool_t`）

所有 `cudaMallocAsync` 都使用某個 Memory Pool，預設為裝置的 **Default Pool**。

### 設定當前 Pool

```cpp
cudaDeviceSetMempool(device, memPool);
cudaDeviceGetMempool(device, &currentPool);
cudaDeviceGetDefaultMempool(device, &defaultPool);
```

### 建立 Explicit Pool

```cpp
// 預設行為的 Explicit Pool
cudaMemPoolProps poolProps = {};
poolProps.allocType = cudaMemAllocationTypePinned;
poolProps.location.id = device;
poolProps.location.type = cudaMemLocationTypeDevice;
cudaMemPoolCreate(&memPool, &poolProps);
```

### IPC 可分享的 Pool（CUDA ≥ 11.3）

```cpp
cudaMemPoolProps poolProps = {};
poolProps.allocType = cudaMemAllocationTypePinned;
poolProps.location.id = cpu_numa_id;
poolProps.location.type = cudaMemLocationTypeHostNuma;
poolProps.handleType = cudaMemHandleTypePosixFileDescriptor;
cudaMemPoolCreate(&ipcMemPool, &poolProps);
```

## 實體記憶體快取行為

Pool 預設會儘量**釋放**實體記憶體。設定 Release Threshold 可讓 Pool 保留記憶體避免頻繁系統呼叫：

```cpp
// 設為 UINT64_MAX = 永不主動縮減 Pool
Cuuint64_t setVal = UINT64_MAX;
cudaMemPoolSetAttribute(memPool, cudaMemPoolAttrReleaseThreshold, &setVal);
```

### 顯式收縮 Pool

```cpp
// 在不需要大量記憶體的階段手動收縮
cudaStreamSynchronize(stream);
cudaMemPoolTrimTo(mempool, 0);  // minBytesToKeep = 0
```

## 使用量統計（CUDA ≥ 11.3）

```cpp
struct usageStatistics {
    cuuint64_t reserved;      // 目前 Pool 佔用的實體記憶體
    cuuint64_t reservedHigh;  // 歷史最高值（watermark）
    cuuint64_t used;          // 已分配出去的記憶體
    cuuint64_t usedHigh;
};

void getUsageStatistics(cudaMemoryPool_t memPool, usageStatistics *stats) {
    cudaMemPoolGetAttribute(memPool, cudaMemPoolAttrReservedMemCurrent, &stats->reserved);
    cudaMemPoolGetAttribute(memPool, cudaMemPoolAttrReservedMemHigh,    &stats->reservedHigh);
    cudaMemPoolGetAttribute(memPool, cudaMemPoolAttrUsedMemCurrent,     &stats->used);
    cudaMemPoolGetAttribute(memPool, cudaMemPoolAttrUsedMemHigh,        &stats->usedHigh);
}

// 重置 watermark
void resetStatistics(cudaMemoryPool_t memPool) {
    cuuint64_t value = 0;
    cudaMemPoolSetAttribute(memPool, cudaMemPoolAttrReservedMemHigh, &value);
    cudaMemPoolSetAttribute(memPool, cudaMemPoolAttrUsedMemHigh, &value);
}
```

## 記憶體重用策略

Driver 優先**重用** `cudaFreeAsync` 釋放的記憶體（同 Pool 內），避免向 OS 申請新記憶體：

- **同 Stream 重用：** 最優先，直接重用同 Stream 內已 free 的記憶體
- **同 Pool 重用：** 其次，從 Pool 中找到可用記憶體
- **新配置：** 最後才向 OS 申請

## 與 cudaMalloc 比較

| 特性 | `cudaMalloc` / `cudaFree` | Stream Ordered Allocator |
|------|--------------------------|--------------------------|
| 隱式同步 | **全域同步** | 無（Stream 排序）|
| 記憶體重用 | 無 | **自動重用** |
| 多庫共用 Pool | 不支援 | 支援（降低總記憶體用量）|
| IPC 分享 | `cudaIpcGetMemHandle` | Pool-based IPC |
| Nsight 支援 | 是 | 是（CUDA 11.3+）|

## 最佳實踐

1. **設定 Release Threshold** — 避免迴圈中反覆向 OS 申請/釋放
2. **在 `cudaFreeAsync` 後立刻重用** — Driver 可感知重用，優化排程
3. **多庫共用同一 Pool** — 減少總記憶體佔用
4. **使用 `cudaStreamPerThread`** — 避免 NULL stream 的全域排序問題

## 相關筆記

- [[CUDA-Programming-Guide-03-ProgrammingInterface]] (Stream 基礎)
- [[CUDA-Programming-Guide-10-VirtualMemoryManagement]]
- [[CUDA-Programming-Guide-05-PerformanceGuidelines]] (Memory Pool 效能建議)
