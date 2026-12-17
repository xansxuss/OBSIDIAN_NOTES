---
title: CUDA Runtime API - Execution Control & Occupancy
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-runtime-api/group__CUDART__EXECUTION.html
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-07
description: Kernel 屬性設定、協作式 Launch、Dynamic Parallelism、Occupancy 計算 API 與 __launch_bounds__ 優化
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - runtime-api
  - execution
  - occupancy
  - kernel-launch
  - cooperative-launch
  - nvidia
---

# Execution Control (6.8) & Occupancy (6.10)

## Kernel 屬性查詢

```cpp
// 查詢 kernel 的資源使用情況
cudaFuncAttributes attr;
cudaFuncGetAttributes(&attr, (const void*)myKernel);

// attr.numRegs         → 每個 thread 使用的暫存器數
// attr.sharedSizeBytes → 靜態 Shared Memory 使用量（bytes）
// attr.constSizeBytes  → Constant Memory 使用量（bytes）
// attr.localSizeBytes  → Local Memory 使用量（bytes）
// attr.maxThreadsPerBlock → 此 kernel 允許的最大 block size
// attr.ptxVersion      → kernel 編譯的 PTX 版本
// attr.binaryVersion   → 二進位 cubin 的 CC 版本
// attr.preferredShmemCarveout → 偏好的 Shared Memory 分割
// attr.maxDynamicSharedSizeBytes → 動態 Shared Memory 最大值
```

## Kernel 屬性設定

```cpp
// 設定 Shared Memory 超出預設上限（opt-in，需 CC 7.0+）
cudaFuncSetAttribute(myKernel,
    cudaFuncAttributeMaxDynamicSharedMemorySize,
    96 * 1024);  // 96 KB（CC 8.0: 最大 164 KB）

// 設定 Shared Memory / L1 cache 偏好
cudaFuncSetCacheConfig(myKernel, cudaFuncCachePreferShared);
cudaFuncSetCacheConfig(myKernel, cudaFuncCachePreferL1);
cudaFuncSetCacheConfig(myKernel, cudaFuncCachePreferEqual);
```

## cudaLaunchKernel（進階 Launch）

```cpp
// 透過函式指標動態 launch（適合函式庫、外掛）
void* args[] = {&d_data, &n, &scale};
cudaLaunchKernel((const void*)myKernel,
    dim3(blocks), dim3(threads),
    args,       // kernel 參數指標陣列
    0,          // shared memory bytes
    stream);
```

## Cooperative Launch（協作式 Kernel，CUDA 9.0+）

允許 **跨 block 同步**（`grid.sync()`），解決傳統 kernel 只能在 block 內同步的限制：

```cpp
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

__global__ void cooperativeKernel(float* data, int n) {
    cg::grid_group grid = cg::this_grid();
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // 第一階段工作
    if (idx < n) data[idx] *= 2.0f;

    grid.sync();  // 跨 block 同步（整個 grid 等待）

    // 第二階段可依賴所有 block 的第一階段結果
    if (idx < n) data[idx] += 1.0f;
}

// Launch Cooperative Kernel
void* args[] = {&d_data, &n};
cudaLaunchCooperativeKernel((const void*)cooperativeKernel,
    dim3(blocks), dim3(threads),
    args, 0, stream);
```

### 使用前提

```cpp
// 確認裝置支援 Cooperative Launch
int supportsCoopLaunch;
cudaDeviceGetAttribute(&supportsCoopLaunch,
    cudaDevAttrCooperativeLaunch, device);
// 要求：blocks 數 ≤ device 上可同時 resident 的 block 數
```

---

## Occupancy 計算 API（6.10）

### 建議 Block Size

```cpp
// 自動找最佳 block size（最大化 Occupancy）
int blockSize, minGridSize;
cudaOccupancyMaxPotentialBlockSize(
    &minGridSize,   // 建議的最小 grid size
    &blockSize,     // 建議的 block size
    myKernel,
    0,              // dynamic shared memory per block
    0               // block size limit（0 = 無限制）
);
int gridSize = (n + blockSize - 1) / blockSize;
myKernel<<<gridSize, blockSize, 0, stream>>>(args);
```

### 計算 Active Blocks per SM

```cpp
// 查詢指定 block size 下每個 SM 能 resident 的 block 數
int numBlocks;
cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    &numBlocks,     // 每個 SM 的 active block 數
    myKernel,
    blockSize,
    0               // dynamic shared memory per block
);
// Occupancy = numBlocks * blockSize / maxThreadsPerSM
```

### 動態 Shared Memory 版本

```cpp
// 若 shared memory 動態計算（例如依 block size 決定）
size_t dynamicSmemBytes = blockSize * sizeof(float);
cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    &numBlocks, myKernel, blockSize, dynamicSmemBytes,
    cudaOccupancyDefault);
```

---

## `__launch_bounds__` 優化（原始碼層級）

```cpp
// 告知編譯器最大 thread 數和最小 blocks/SM，讓其更激進地優化暫存器分配
__global__ void __launch_bounds__(maxThreadsPerBlock, minBlocksPerMultiprocessor)
myOptimizedKernel(float* data, int n) {
    // ...
}

// 範例：blockSize=256, 至少 4 blocks/SM（限制暫存器防止 spilling）
__global__ void __launch_bounds__(256, 4)
vectorAdd(float* a, float* b, float* c, int n) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx < n) c[idx] = a[idx] + b[idx];
}
```

與 `-maxrregcount` 的差異：`__launch_bounds__` 是 per-kernel，`-maxrregcount` 是 per-file。

---

## Dynamic Parallelism（Device 端 Launch，CC 3.5+）

在 kernel 內部 launch 子 kernel：

```cpp
__global__ void parentKernel(float* data, int n) {
    if (threadIdx.x == 0) {
        // Device 端 launch（CC 3.5+ 支援）
        int childBlocks  = (n / gridDim.x + 255) / 256;
        childKernel<<<childBlocks, 256>>>(
            data + blockIdx.x * (n / gridDim.x),
            n / gridDim.x
        );
        // 等待子 kernel 完成（device 端同步）
        cudaDeviceSynchronize();  // ⚠️ CC 9.0+ 已不支援此用法
    }
}
```

> CC 9.0+ 移除了 device 端 `cudaDeviceSynchronize()` 的支援，建議改用 Cooperative Groups 或 Stream Capture

---

## Version Management (6.29)

```cpp
// 查詢 Runtime 版本（格式：Major*1000 + Minor*10）
int runtimeVer;
cudaRuntimeGetVersion(&runtimeVer);  // 例：12060 = CUDA 12.6

// 查詢 Driver 版本
int driverVer;
cudaDriverGetVersion(&driverVer);    // 例：12060

printf("Runtime: %d.%d, Driver: %d.%d\n",
       runtimeVer/1000, (runtimeVer%100)/10,
       driverVer/1000,  (driverVer%100)/10);
```

---

## Profiler Control (6.34)

```cpp
// 動態控制 Nsight / nvprof 範圍
cudaProfilerStart();
// ... 要 profile 的 kernel ...
cudaProfilerStop();
```

---

## Execution 常用 Flag 與常數

| 常數 | 值 | 說明 |
|------|----|------|
| `cudaFuncCachePreferNone` | 0 | 無偏好 |
| `cudaFuncCachePreferShared` | 1 | 偏好大 Shared Memory |
| `cudaFuncCachePreferL1` | 2 | 偏好大 L1 |
| `cudaFuncCachePreferEqual` | 3 | 相等分割 |
| `cudaFuncAttributeMaxDynamicSharedMemorySize` | - | 動態 Shared Memory 上限（opt-in） |
| `cudaFuncAttributePreferredSharedMemoryCarveout` | - | Shared Memory 分割偏好（% of maximum） |
