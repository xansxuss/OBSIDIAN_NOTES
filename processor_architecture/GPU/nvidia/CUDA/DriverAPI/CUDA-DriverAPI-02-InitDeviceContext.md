---
title: CUDA Driver API - 初始化、裝置與 Context 管理
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-driver-api/group__CUDA__CTX.html
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-08
description: cuInit、錯誤處理、裝置查詢、Primary Context、Context 堆疊與 Green Contexts 的用法與範例
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - driver-api
  - context
  - primary-context
  - green-context
  - nvidia
---

# 初始化 / 裝置 / Context（6.2–6.9、6.35）

> Runtime 對照：[[CUDA-RuntimeAPI-02-DeviceManagement]]、[[CUDA-RuntimeAPI-03-ErrorHandling]]

## 錯誤處理（6.2）

Driver API 函式回傳 `CUresult`（`CUDA_SUCCESS` = 0），沒有 `cudaGetLastError` 這類全域旗標，必須逐一檢查回傳值。

```cpp
#include <cuda.h>
#include <cstdio>
#include <cstdlib>

// 檢查巨集：失敗時印出錯誤名稱與說明後結束
#define CU_CHECK(call)                                              \
    do {                                                            \
        CUresult _r = (call);                                       \
        if (_r != CUDA_SUCCESS) {                                   \
            const char *name = nullptr, *msg = nullptr;             \
            cuGetErrorName(_r, &name);                              \
            cuGetErrorString(_r, &msg);                             \
            fprintf(stderr, "%s:%d %s (%s)\n", __FILE__, __LINE__,  \
                    name ? name : "?", msg ? msg : "?");            \
            exit(EXIT_FAILURE);                                     \
        }                                                           \
    } while (0)
```

完整 `CUresult` 錯誤碼清單見既有筆記 [[CUresult]]。常見錯誤碼：`CUDA_ERROR_NOT_INITIALIZED`（忘了 `cuInit`）、`CUDA_ERROR_INVALID_CONTEXT`（thread 沒有 current context）、`CUDA_ERROR_OUT_OF_MEMORY`、`CUDA_ERROR_NO_BINARY_FOR_GPU`（cubin 與裝置 CC 不符）、`CUDA_ERROR_INVALID_PTX`。

## 初始化與版本（6.3、6.4）

```cpp
CU_CHECK(cuInit(0));            // flags 必須為 0；所有其他 Driver API 之前必須先呼叫

int drvVer = 0;
CU_CHECK(cuDriverGetVersion(&drvVer));   // 例：12060 → 12.6
```

## 裝置管理（6.5）

```cpp
int count = 0;
CU_CHECK(cuDeviceGetCount(&count));

CUdevice dev;
CU_CHECK(cuDeviceGet(&dev, 0));          // CUdevice 其實是 int ordinal

char name[256];
CU_CHECK(cuDeviceGetName(name, sizeof(name), dev));

size_t total;
CU_CHECK(cuDeviceTotalMem(&total, dev));

// 查詢單一屬性（取代 Runtime 的 cudaDeviceProp 整包查詢）
int smCount, ccMajor, ccMinor;
CU_CHECK(cuDeviceGetAttribute(&smCount, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev));
CU_CHECK(cuDeviceGetAttribute(&ccMajor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev));
CU_CHECK(cuDeviceGetAttribute(&ccMinor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev));

// UUID / PCI 位址：多 GPU 辨識裝置
CUuuid uuid;  CU_CHECK(cuDeviceGetUuid(&uuid, dev));
char pci[32]; CU_CHECK(cuDeviceGetPCIBusId(pci, sizeof(pci), dev));
```

| 常用屬性 | 說明 |
|----------|------|
| `CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK` | 每 block 最大 thread 數 |
| `..._MAX_SHARED_MEMORY_PER_BLOCK_OPTIN` | opt-in 的 shared memory 上限 |
| `..._UNIFIED_ADDRESSING` | 是否支援 UVA |
| `..._MANAGED_MEMORY` | 是否支援 managed memory |
| `..._VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED` | 是否支援 VMM API |
| `..._MEMORY_POOLS_SUPPORTED` | 是否支援 stream-ordered pool |
| `..._COOPERATIVE_LAUNCH` | Cooperative launch 支援 |

`cuDeviceCanAccessPeer` 與 P2P 相關見 [[CUDA-DriverAPI-04-MemoryManagement]]。

## Primary Context（6.7）

每個 device 每個 process 一份、有參照計數，Runtime API 用的就是它。

```cpp
CUcontext ctx;
CU_CHECK(cuDevicePrimaryCtxRetain(&ctx, dev));   // 參照 +1，必要時建立
CU_CHECK(cuCtxSetCurrent(ctx));

// ... 工作 ...

CU_CHECK(cuDevicePrimaryCtxRelease(dev));        // 參照 -1，歸零才銷毀
```

| API | 用途 |
|-----|------|
| `cuDevicePrimaryCtxRetain/Release` | 取得 / 釋放參照 |
| `cuDevicePrimaryCtxSetFlags` | 設定排程旗標（需在 context 啟用前） |
| `cuDevicePrimaryCtxGetState` | 查詢 flags 與是否 active |
| `cuDevicePrimaryCtxReset` | 強制銷毀（會破壞其他使用者，慎用） |

**與 Runtime 函式庫共存的標準做法**：用 `cuDevicePrimaryCtxRetain` 取得與 Runtime 相同的 context，而不是自己 `cuCtxCreate` 新建，避免多一份 context 的記憶體與切換成本。

## 一般 Context（6.8）

```cpp
CUcontext ctx;
CU_CHECK(cuCtxCreate(&ctx, CU_CTX_SCHED_AUTO, dev));   // 建立後自動成為 current 並 push 到堆疊
// CUDA 12.5+ 另有以 CUctxCreateParams 傳參的 cuCtxCreate_v4

CU_CHECK(cuCtxPushCurrent(otherCtx));    // 堆疊操作
CU_CHECK(cuCtxPopCurrent(nullptr));

CU_CHECK(cuCtxSynchronize());            // 等 context 內所有工作完成
CU_CHECK(cuCtxDestroy(ctx));
```

- 每個 host thread 有一個 **current context**；Driver API 幾乎所有呼叫都以它為作用對象
- 同一個 context 可同時在多個 host thread 成為 current，不需要先從其他 thread 解除
- 常用查詢 / 限制：

```cpp
size_t stackSize;
CU_CHECK(cuCtxGetLimit(&stackSize, CU_LIMIT_STACK_SIZE));
CU_CHECK(cuCtxSetLimit(CU_LIMIT_PRINTF_FIFO_SIZE, 8 << 20));
CU_CHECK(cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, 16 << 20));  // L2 持久化額度
```

| Flag | 行為 |
|------|------|
| `CU_CTX_SCHED_AUTO` | 依 CPU 核心數自動選 spin 或 yield |
| `CU_CTX_SCHED_SPIN` | 忙等，延遲最低、耗 CPU |
| `CU_CTX_SCHED_YIELD` | 讓出 CPU |
| `CU_CTX_SCHED_BLOCKING_SYNC` | 以 blocking 同步等待 |
| `CU_CTX_MAP_HOST` | 支援 mapped pinned 配置 |

`[DEPRECATED]` 的 6.6 / 6.9（如 `cuDeviceGetProperties`、`cuCtxAttach`）不建議使用。

## Green Contexts（6.35，CUDA 12.4+）

將 GPU 的 SM 切成獨立資源分區，讓不同 context 各自綁定一組 SM，達成 SM 層級隔離（例如低延遲推論與背景訓練並存）。

```cpp
// 1. 取得裝置 SM 資源
CUdevResource smRes;
CU_CHECK(cuDeviceGetDevResource(dev, &smRes, CU_DEV_RESOURCE_TYPE_SM));

// 2. 切分成若干組（每組至少 minCount 個 SM）
CUdevResource groups[2], remaining;
unsigned nbGroups = 2;
CU_CHECK(cuDevSmResourceSplitByCount(groups, &nbGroups, &smRes, &remaining,
                                     0, /*minSmCount=*/16));

// 3. 建 resource descriptor → green context → stream
CUdevResourceDesc desc;
CU_CHECK(cuDevResourceGenerateDesc(&desc, &groups[0], 1));
CUgreenCtx gctx;
CU_CHECK(cuGreenCtxCreate(&gctx, desc, dev, CU_GREEN_CTX_DEFAULT_STREAM));
CUstream s;
CU_CHECK(cuGreenCtxStreamCreate(&s, gctx, CU_STREAM_NON_BLOCKING, 0));
```

用 `cuCtxFromGreenCtx` 可轉為一般 `CUcontext`。對照 MPS 與 MIG：Green Context 不需要多 process，也不需要硬體分割。

## 完整初始化範本

```cpp
int main() {
    CU_CHECK(cuInit(0));
    CUdevice dev;  CU_CHECK(cuDeviceGet(&dev, 0));
    CUcontext ctx; CU_CHECK(cuDevicePrimaryCtxRetain(&ctx, dev));
    CU_CHECK(cuCtxSetCurrent(ctx));

    // ... 載入 module、配置記憶體、launch kernel ...

    CU_CHECK(cuCtxSynchronize());
    CU_CHECK(cuDevicePrimaryCtxRelease(dev));
    return 0;
}
```
