---
title: "CUDA Programming Guide Ch12 - Graph Memory Nodes"
source: "https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/index.html#graph-memory-nodes"
author: ""
published: ""
created: 2026-11-07
description: "說明 CUDA Graph Memory Nodes：在 Graph 中管理記憶體分配/釋放節點的 GPU ordered lifetime 語意與實體記憶體重用機制。"
categorization: "GPU/CUDA/記憶體管理"
tags:
  - CUDA
  - GraphMemory
  - CUDAGraph
  - 記憶體管理
  - cudaMallocAsync
---

## 12.1 概述

**Graph Memory Nodes** 允許 CUDA Graph 建立並擁有記憶體分配。核心特性：

- **GPU Ordered Lifetime（GPU 排序生命週期）**：記憶體的合法存取時間由 GPU 執行順序（非 API 呼叫順序）決定
- **固定虛擬位址**：Graph allocation 的虛擬位址在 allocation node 的生命週期內固定，不因底層實體記憶體改變而變動
- **實體記憶體重用**：不重疊生命週期的 allocation 可共享同一實體記憶體，降低記憶體用量

> Graph allocation 的位址在重複 instantiation 和 launch 中保持不變，可直接在 graph 中被其他操作參照。

---

## 12.2 支援度確認

```cpp
int driverVersion = 0;
int deviceSupportsMemoryPools = 0;
int deviceSupportsMemoryNodes = 0;

cudaDriverGetVersion(&driverVersion);
if (driverVersion >= 11020) {
    cudaDeviceGetAttribute(&deviceSupportsMemoryPools,
                           cudaDevAttrMemoryPoolsSupported, device);
}
// 需要 Driver >= 11.4 且支援 Memory Pools
deviceSupportsMemoryNodes = (driverVersion >= 11040) && (deviceSupportsMemoryPools != 0);
```

> 在 driver 版本檢查內做 attribute query，可避免 11.0/11.1 驅動回傳 invalid value 錯誤。

---

## 12.3 API 基本概念

### 術語
- **Allocation Node**：分配記憶體的 graph node
- **Free Node**：釋放記憶體的 graph node
- **Graph Allocation**：由 allocation node 建立的記憶體

### Allocation 生命週期
Graph allocation 的生命週期**從 GPU 執行到 allocation node 時開始**，在以下情況之一結束：
1. GPU 執行到對應的 free graph node
2. GPU 執行到 `cudaFreeAsync()` stream call
3. 呼叫 `cudaFree()` 時（立即結束）

> ⚠️ **重要**：Graph 被銷毀並**不會自動釋放** live graph allocation。必須在另一個 graph 或用 `cudaFreeAsync()`/`cudaFree()` 明確釋放。

### 排序要求
操作存取 graph 記憶體必須：
- 在 allocation node **之後**排序
- 在釋放記憶體的操作**之前**排序

---

## 12.3.1 Graph Node API

### 建立 Allocation 和 Free 節點

```cpp
// 建立空白 graph
cudaGraph_t graph;
cudaGraphCreate(&graph, 0);

// 設定 allocation 參數
cudaMemAllocNodeParams params = {};
params.poolProps.allocType  = cudaMemAllocationTypePinned;
params.poolProps.location.type = cudaMemLocationTypeDevice;
params.poolProps.location.id = 0;  // 居住在 device 0
params.bytesize = size;

// 建立 allocation node
cudaGraphNode_t allocNode;
cudaGraphAddMemAllocNode(&allocNode, graph, NULL, 0, &params);
// params.dptr 現在含有分配到的虛擬位址

// 建立依賴於 allocNode 的 kernel nodes
nodeParams->kernelParams[0] = params.dptr;
cudaGraphNode_t a, b, c;
cudaGraphAddKernelNode(&a, graph, &allocNode, 1, &nodeParams);
cudaGraphAddKernelNode(&b, graph, &a, 1, &nodeParams);
cudaGraphAddKernelNode(&c, graph, &a, 1, &nodeParams);

// free node 必須在所有使用 allocation 的 node 之後
cudaGraphNode_t dependencies[2] = {b, c};
cudaGraphNode_t freeNode;
cudaGraphAddMemFreeNode(&freeNode, graph, dependencies, 2, params.dptr);
```

---

## 12.3.2 Stream Capture 方式建立

```cpp
// 使用 cudaMallocAsync/cudaFreeAsync 配合 stream capture
cudaMallocAsync(&dptr, size, stream1);
kernel_A<<<..., stream1>>>(dptr, ...);

// Fork 到 stream2
cudaEventRecord(event1, stream1);
cudaStreamWaitEvent(stream2, event1);

kernel_B<<<..., stream1>>>(dptr, ...);
kernel_C<<<..., stream2>>>(dptr, ...);  // 自動依賴 allocation node

// 合回 stream1
cudaEventRecord(event2, stream2);
cudaStreamWaitEvent(stream1, event2);

cudaFreeAsync(dptr, stream1);  // 建立 free node
cudaStreamEndCapture(stream1, &graph);
```

---

## 12.3.3 在分配 Graph 外存取 Graph Allocation

Graph allocation 可以持續到 graph 執行結束後存取，條件是後續存取必須通過 CUDA events/stream ordering 建立正確依賴：

```cpp
// 方式 1：使用單一 stream 保序
cudaGraphLaunch(allocGraphExec, stream);
kernel<<<..., stream>>>(dptr, ...);  // 自動在 launch 後
cudaFreeAsync(dptr, stream);

// 方式 2：用 events 建立跨 stream 依賴
cudaGraphLaunch(allocGraphExec, allocStream);
cudaEventRecord(allocEvent, allocStream);
cudaStreamWaitEvent(stream2, allocEvent);
kernel<<<..., stream2>>>(dptr, ...);
cudaStreamRecordEvent(doneEvent, stream2);
cudaStreamWaitEvent(stream3, doneEvent);
cudaGraphLaunch(freeGraphExec, stream3);
```

---

## 12.3.4 `cudaGraphInstantiateFlagAutoFreeOnLaunch`

允許 graph 在還有未釋放 allocation 的情況下重新 launch，launch 時自動插入非同步 free：

```cpp
cudaGraphInstantiateWithFlags(&producer, graph,
                              cudaGraphInstantiateFlagAutoFreeOnLaunch);

// 循環 launch 不需手動追蹤 allocation
do {
    cudaGraphLaunch(producer, myStream);
    cudaGraphLaunch(consumer1, myStream);
    if (launchConsumer2)
        cudaGraphLaunch(consumer2, myStream);
} while (determineAction(&launchConsumer2));

// 程式結束前仍需明確釋放（flag 不影響 graph 銷毀行為）
cudaFreeAsync(data1, myStream);
cudaFreeAsync(data2, myStream);
```

---

## 12.4 優化記憶體重用

### 虛擬位址重用（Graph 內部）
- 生命週期不重疊的 allocation 可重用相同虛擬位址
- 相同位址的不同 allocation 不保證唯一性

### 實體記憶體共享（Graph 間）
- 不會同時執行的 graph 可共享實體記憶體
- CUDA 以虛擬 alias 映射實體頁面給不同 graph 的不同虛擬位址

---

## 12.5 效能考量

### 重映射（Remap）的觸發情境
1. **切換 launch stream**：CUDA 需要重映射記憶體
2. **trim 操作**（`cudaDeviceGraphMemTrim`）後重新映射
3. **unfreed allocation 衝突**：重新 launch 前需 remap

> **最佳實踐**：始終將含有 allocation node 的 graph launch 到**同一個 stream**，可避免重映射開銷。

### `cudaGraphUpload` 分離映射成本

```cpp
// 預先映射，避免 launch 時的映射開銷
cudaGraphUpload(graphExec, uploadStream);
// 後續 launch 到相同 stream 不需重映射
cudaGraphLaunch(graphExec, uploadStream);
```

---

## 12.6 實體記憶體用量管理

```cpp
// 明確釋放未使用的 graph 記憶體回 OS
cudaDeviceGraphMemTrim(device);

// 查詢 graph 記憶體使用量
size_t reservedMem, usedMem;
cudaDeviceGetGraphMemAttribute(device, cudaGraphMemAttrReservedMemCurrent, &reservedMem);
cudaDeviceGetGraphMemAttribute(device, cudaGraphMemAttrUsedMemCurrent, &usedMem);
```

> `cudaDeviceGraphMemTrim` 操作的記憶體池與 `cudaMemPoolTrimTo()` 的 stream ordered allocator pool 不同。

---

## 12.7 Peer Access（多 GPU 存取）

```cpp
// 配置多 GPU 存取的 allocation node
cudaMemAllocNodeParams params = {};
params.poolProps.location.id = 1;  // 居住在 device 1
params.bytesize = size;

cudaMemAccessDesc accessDescs[2];
accessDescs[0].flags = cudaMemAccessFlagsProtReadWrite;
accessDescs[0].location.type = cudaMemLocationTypeDevice;
accessDescs[0].location.id = 0;  // device 0 也可存取
accessDescs[1].location.id = 2;  // device 2 也可存取
params.accessDescCount = 2;
params.accessDescs = accessDescs;
// device 1（居住地）自動允許存取，不需列入 accessDescs

cudaGraphAddMemAllocNode(&allocNode, graph, NULL, 0, &params);
```

---

## 相關章節

- [[CUDA-Programming-Guide-11-StreamOrderedMemory]]：`cudaMallocAsync`/`cudaFreeAsync` stream ordered allocator
- [[CUDA-Programming-Guide-03-ProgrammingInterface]]：CUDA Graph 基礎 API
