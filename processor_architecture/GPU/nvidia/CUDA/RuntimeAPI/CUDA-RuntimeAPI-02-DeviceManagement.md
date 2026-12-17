---
title: CUDA Runtime API - Device Management
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-runtime-api/group__CUDART__DEVICE.html
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-07
description: CUDA 裝置查詢、選擇、屬性讀取、IPC 記憶體共享與 cudaDeviceProp 重要欄位速查
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - runtime-api
  - device-management
  - cudaDeviceProp
  - IPC
  - nvidia
---

# Device Management (6.1)

## 裝置列舉與選擇

```cpp
// 取得裝置數量（部署時可用性測試）
int count;
cudaError_t err = cudaGetDeviceCount(&count);
// err == cudaErrorNoDevice → 無 CUDA 裝置
// err == cudaErrorInsufficientDriver → 驅動版本不足

// 設定/查詢當前裝置
cudaSetDevice(0);
int dev;
cudaGetDevice(&dev);

// 根據屬性需求自動選擇最佳裝置
cudaDeviceProp prop;
memset(&prop, 0, sizeof(prop));
prop.major = 7;              // 要求 CC ≥ 7.x
int best_dev;
cudaChooseDevice(&best_dev, &prop);

// 初始化裝置（CUDA 12.x+，可在 cudaMalloc 前顯式初始化）
cudaInitDevice(0, 0, 0);
```

## 屬性查詢

```cpp
// 完整屬性結構
cudaDeviceProp prop;
cudaGetDeviceProperties(&prop, device);

// 單一屬性查詢（較輕量）
int value;
cudaDeviceGetAttribute(&value, cudaDevAttrMultiProcessorCount, device);
```

### cudaDeviceProp 重要欄位

| 欄位 | 說明 |
|------|------|
| `name[256]` | GPU 名稱字串（如 "NVIDIA GeForce RTX 4070 SUPER"） |
| `uuid` | 128-bit UUID |
| `totalGlobalMem` | 全域記憶體大小（bytes） |
| `sharedMemPerBlock` | 每個 block 的 Shared Memory 上限 |
| `sharedMemPerBlockOptin` | 動態 Shared Memory 最大值（opt-in） |
| `regsPerBlock` | 每個 block 的暫存器數上限 |
| `warpSize` | Warp 大小（通常 = 32） |
| `maxThreadsPerBlock` | 每個 block 最大 threads 數（通常 = 1024） |
| `maxThreadsDim[3]` | block 三維最大值 `[x, y, z]` |
| `maxGridSize[3]` | grid 三維最大值 `[x, y, z]` |
| `clockRate` | SM 時鐘頻率（KHz） |
| `memoryClockRate` | 記憶體時鐘頻率（KHz） |
| `memoryBusWidth` | 記憶體匯流排寬度（bits） |
| `l2CacheSize` | L2 Cache 大小（bytes） |
| `maxThreadsPerMultiProcessor` | 每個 SM 最大 thread 數 |
| `multiProcessorCount` | SM 數量 |
| `computeCapabilityMajor/Minor` | Compute Capability 版本 |
| `asyncEngineCount` | 非同步 copy engines 數量 |
| `canMapHostMemory` | 是否支援 Zero-Copy |
| `concurrentKernels` | 是否支援多 kernel 並行 |
| `unifiedAddressing` | 是否支援 Unified Addressing |
| `managedMemory` | 是否支援 Managed Memory |
| `pciBusID/pciDeviceID` | PCI 拓撲資訊 |
| `numaConfig` | NUMA 設定（CC 8.0+） |
| `maxPersistingL2CacheSize` | L2 持久化快取上限（CC 8.0+） |

### cudaDeviceAttr 常用屬性（`cudaDeviceGetAttribute`）

```cpp
// 範例：查詢 SM 數量、Shared Memory 大小
int sms, smem;
cudaDeviceGetAttribute(&sms,  cudaDevAttrMultiProcessorCount, dev);
cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlock, dev);

// 查詢 L2 持久化快取上限
int maxL2;
cudaDeviceGetAttribute(&maxL2, cudaDevAttrMaxPersistingL2CacheSize, dev);
```

## 裝置設定

```cpp
// Cache 配置（L1 vs Shared Memory 比例）
cudaDeviceSetCacheConfig(cudaFuncCachePreferShared); // prefer Shared
cudaDeviceSetCacheConfig(cudaFuncCachePreferL1);     // prefer L1
cudaDeviceSetCacheConfig(cudaFuncCachePreferEqual);  // equal
cudaDeviceSetCacheConfig(cudaFuncCachePreferNone);   // 無偏好

// Resource limit
size_t stackSize;
cudaDeviceGetLimit(&stackSize, cudaLimitStackSize);     // 每個 thread 的 stack
cudaDeviceSetLimit(cudaLimitMallocHeapSize, 64*1024*1024); // device malloc heap
cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 2*1024*1024); // L2 持久化

// 等待 device 完成所有工作
cudaDeviceSynchronize();

// 重置 device（銷毀所有 allocation & state）
cudaDeviceReset();  // ⚠️ 謹慎使用！共享 context 的其他使用者也受影響
```

## Memory Pool（CUDA 11.2+）

```cpp
// 取得/設定 device 的 MemPool
cudaMemPool_t pool;
cudaDeviceGetDefaultMemPool(&pool, device);
cudaDeviceGetMemPool(&pool, device);
cudaDeviceSetMemPool(device, pool);
```

## IPC（Inter-Process Communication）記憶體共享

```cpp
// === Process A：匯出記憶體 handle ===
void *d_data;
cudaMalloc(&d_data, size);
cudaIpcMemHandle_t handle;
cudaIpcGetMemHandle(&handle, d_data);
// 透過 socket/pipe 傳送 handle 給 Process B

// === Process B：匯入並使用 ===
void *d_imported;
cudaIpcOpenMemHandle(&d_imported, handle, cudaIpcMemLazyEnablePeerAccess);
// 使用 d_imported...
cudaIpcCloseMemHandle(d_imported);  // 完成後關閉
```

### IPC Event（同步用）

```cpp
// Process A
cudaEvent_t event;
cudaEventCreate(&event, cudaEventInterprocess | cudaEventDisableTiming);
cudaEventRecord(event, stream);
cudaIpcEventHandle_t evHandle;
cudaIpcGetEventHandle(&evHandle, event);

// Process B
cudaEvent_t importedEvent;
cudaIpcOpenEventHandle(&importedEvent, evHandle);
cudaStreamWaitEvent(stream, importedEvent, 0);
```

## Async Notification（CUDA 12.3+）

```cpp
// 非同步回調通知（如 ECC 錯誤、記憶體不足等 device 事件）
cudaAsyncCallbackHandle_t handle;
cudaDeviceRegisterAsyncNotification(device, myCallback, userData, &handle);
// ...
cudaDeviceUnregisterAsyncNotification(device, handle);
```

## P2P 裝置查詢

```cpp
// 查詢兩裝置間 P2P 連結屬性
int perfRank;
cudaDeviceGetP2PAttribute(&perfRank, cudaDevP2PAttrPerformanceRank, src, dst);
// 0 = 最佳連結; 越大越差

// 查詢 P2P 存取支援
int canAccess;
cudaDeviceGetP2PAttribute(&canAccess, cudaDevP2PAttrAccessSupported, src, dst);
```

---

## 常見初始化樣板

```cpp
#include <cuda_runtime.h>
#include <stdio.h>

int main() {
    int deviceCount;
    cudaError_t err = cudaGetDeviceCount(&deviceCount);
    if (err == cudaErrorNoDevice || deviceCount == 0) {
        fprintf(stderr, "No CUDA device found.\n");
        return -1;
    }

    // 選用計算能力最高的裝置
    int bestDev = 0, bestCC = 0;
    for (int i = 0; i < deviceCount; i++) {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, i);
        int cc = prop.major * 10 + prop.minor;
        if (cc > bestCC) { bestCC = cc; bestDev = i; }
    }
    cudaSetDevice(bestDev);

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, bestDev);
    printf("Using: %s (CC %d.%d, %d SMs, %.1f GB)\n",
           prop.name, prop.major, prop.minor,
           prop.multiProcessorCount,
           prop.totalGlobalMem / 1e9);
    return 0;
}
```
