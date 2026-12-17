---
title: "CUDA Programming Guide Ch17 - Driver API"
source: "https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/index.html#driver-api"
author: ""
published: ""
created: 2026-11-07
description: "CUDA Driver API 的低階 C 介面：Context、Module、Kernel 執行、與 Runtime API 互通及函式指標動態存取。"
categorization: "GPU/CUDA/Driver-API"
tags:
  - CUDA
  - DriverAPI
  - CUcontext
  - CUmodule
  - PTX
  - JIT
---

## 概述

Driver API 是 CUDA 的低階 C 介面，實作於 `cuda.dll` / `cuda.so`（隨驅動程式安裝）。所有進入點以 `cu` 為前綴。

**特性：**
- Handle-based 命令式 API
- 物件以不透明的 Handle 參照
- 使用前必須呼叫 `cuInit()`
- 與 [[CUDA-Programming-Guide-03-ProgrammingInterface]] Runtime API 可互通

---

## 主要物件

| 物件 | Handle | 說明 |
|------|--------|------|
| Device | `CUdevice` | CUDA 裝置 |
| Context | `CUcontext` | 類似 CPU 行程 |
| Module | `CUmodule` | 類似動態函式庫（DLL） |
| Function | `CUfunction` | Kernel |
| Heap Memory | `CUdeviceptr` | 裝置記憶體指標 |
| CUDA Array | `CUarray` | 1D/2D 資料容器（供紋理/表面使用）|
| Texture Object | `CUtexref` | 紋理描述物件 |
| Stream | `CUstream` | CUDA Stream |
| Event | `CUevent` | CUDA Event |

---

## 17.1 Context（上下文）

Context 類似 CPU 行程，每個 Context 有獨立的位址空間：
- 不同 Context 的 `CUdeviceptr` 值指向不同記憶體位置
- 每個 host thread 同一時間只能有一個 current context

### Context 堆疊操作

```cpp
// 建立並設為 current
CUcontext ctx;
cuCtxCreate(&ctx, 0, device);  // 推入堆疊，usage count = 1

// 移出（浮動 context）
cuCtxPopCurrent(&prevCtx);

// 附著/分離（usage count 管理）
cuCtxAttach(&ctx, 0);    // usage count++
cuCtxDetach(ctx);        // usage count--（count=0 時銷毀）

// 訪問 Runtime 建立的 primary context
cuDevicePrimaryCtxRetain(&ctx, device);
```

### 多函式庫情境管理
```cpp
// 函式庫使用 Push/Pop 以不干擾呼叫者的 context
cuCtxPushCurrent(libCtx);
// ... 函式庫工作 ...
cuCtxPopCurrent(NULL);
```

---

## 17.2 Module（模組）

Module 是可動態載入的裝置程式碼包，類似 DLL：

```cpp
// 從 PTX 檔案載入
CUmodule module;
cuModuleLoad(&module, "myModule.ptx");

// 取得 Kernel 函式 handle
CUfunction kernel;
cuModuleGetFunction(&kernel, module, "MyKernel");
```

### 從 PTX 字串載入（含錯誤記錄）

```cpp
#define BUFFER_SIZE 8192
char error_log[BUFFER_SIZE];
CUjit_option options[] = {
    CU_JIT_ERROR_LOG_BUFFER,
    CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
    CU_JIT_TARGET_FROM_CUCONTEXT
};
void* values[] = { error_log, (void*)BUFFER_SIZE, 0 };
CUresult err = cuModuleLoadDataEx(&module, ptxCode, 3, options, values);
if (err != CUDA_SUCCESS)
    printf("JIT error: %s\n", error_log);
```

### 多 PTX 連結（Link API）

```cpp
CUlinkState linkState;
CUjit_option opts[6];
// ... 設定選項（時間、日誌）...
cuLinkCreate(6, opts, values, &linkState);
cuLinkAddData(linkState, CU_JIT_INPUT_PTX, ptxCode0, len0, ...);
cuLinkAddData(linkState, CU_JIT_INPUT_PTX, ptxCode1, len1, ...);
void* cubin; size_t cubinSize;
cuLinkComplete(linkState, &cubin, &cubinSize);
cuModuleLoadData(&module, cubin);
cuLinkDestroy(linkState);
```

> **重要：** 要確保對未來架構的相容性，應嵌入 PTX 而非 binary code。

---

## 17.3 Kernel 執行

```cpp
// 傳遞參數（pointer 陣列方式）
void* args[] = { &d_A, &d_B, &d_C, &N };
cuLaunchKernel(vecAdd,
    gridX, gridY, gridZ,    // grid 維度
    blockX, blockY, blockZ, // block 維度
    sharedMem, stream,
    args, NULL);
```

### 參數對齊（CU_LAUNCH_PARAM_BUFFER_POINTER）

```c
#define ALIGN_UP(offset, alignment) \
    (offset) = ((offset) + (alignment) - 1) & ~((alignment) - 1)
#define ADD_TO_PARAM_BUFFER(value, alignment)    \
    do {                                          \
        paramBufferSize = ALIGN_UP(paramBufferSize, alignment); \
        memcpy(paramBuffer + paramBufferSize, &(value), sizeof(value)); \
        paramBufferSize += sizeof(value);         \
    } while(0)

// 注意：float4 alignment = 16，float2 alignment = 8
int i;   ADD_TO_PARAM_BUFFER(i, __alignof(i));
float4 f4; ADD_TO_PARAM_BUFFER(f4, 16);

void* extra[] = {
    CU_LAUNCH_PARAM_BUFFER_POINTER, paramBuffer,
    CU_LAUNCH_PARAM_BUFFER_SIZE,    &paramBufferSize,
    CU_LAUNCH_PARAM_END
};
cuLaunchKernel(func, ..., 0, 0, NULL, extra);
```

---

## 17.4 Runtime 與 Driver API 互通

```cpp
// Runtime 建立的 primary context 可由 Driver API 存取
CUcontext ctx;
cuCtxGetCurrent(&ctx);  // 取得 Runtime 初始化建立的 context

// CUdeviceptr 與 cudaMalloc 指標可互相轉換
CUdeviceptr devPtr;
float* d_data;
cuMemAlloc(&devPtr, size);
d_data = (float*)devPtr;    // 轉為一般指標

cudaMalloc(&d_data, size);
devPtr = (CUdeviceptr)d_data; // 轉為 CUdeviceptr
```

> Driver API 程式可呼叫 Runtime API 函式庫（如 cuFFT、cuBLAS）。

---

## 17.5 Driver Entry Point Access（動態函式指標）

CUDA 11.3+ 提供在執行時取得 Driver API 函式指標的機制，類似 `dlsym` / `GetProcAddress`。

### 函式指標型別定義

標頭檔對應關係：
| API 標頭 | Typedef 標頭 |
|---------|-------------|
| `cuda.h` | `cudaTypedefs.h` |
| `cudaGL.h` | `cudaGLTypedefs.h` |
| ... | ... |

```cpp
// cudaTypedefs.h 中的 typedef 範例
typedef CUresult (CUDAAPI *PFN_cuMemAlloc_v3020)(CUdeviceptr_v2*, size_t);
typedef CUresult (CUDAAPI *PFN_cuMemAlloc_v2000)(CUdeviceptr_v1*, unsigned int);
// 無 _v* 後綴 = 最新版本
typedef CUresult (CUDAAPI *PFN_cuMemAlloc)(...);
```

### Driver API 取得函式指標

```cpp
#include <cudaTypedefs.h>

PFN_cuStreamBeginCapture_v10010 pfn_v2;
// 指定 CUDA 版本 10010 = CUDA 10.1
cuGetProcAddress("cuStreamBeginCapture", &pfn_v2, 10010,
                 CU_GET_PROC_ADDRESS_DEFAULT, &driverStatus);

// 取得最新版本（使用 CUDA_VERSION）
PFN_cuStreamBeginCapture pfn_latest;
cuGetProcAddress("cuStreamBeginCapture", &pfn_latest, CUDA_VERSION,
                 CU_GET_PROC_ADDRESS_DEFAULT, &driverStatus);
```

### Runtime API 取得函式指標

```cpp
PFN_cuMemAllocAsync pfn;
cudaGetDriverEntryPoint("cuMemAllocAsync", &pfn,
                        cudaEnableDefault, &driverStatus);
if (driverStatus == cudaDriverEntryPointSuccess && pfn)
    pfn(...);
```

### 存取新功能（舊 Toolkit + 新 Driver）

```cpp
// 使用 CUDA 11.3 Toolkit，但想用 CUDA 12.0 的 cuFoo
typedef CUresult (CUDAAPI *PFN_cuFoo)(...);
PFN_cuFoo pfn_cuFoo = NULL;
int driverVersion;
cuDriverGetVersion(&driverVersion);
cuGetProcAddress("cuFoo", &pfn_cuFoo, driverVersion,
                 CU_GET_PROC_ADDRESS_DEFAULT, &driverStatus);
if (pfn_cuFoo) pfn_cuFoo(...);
```

### 錯誤碼

```cpp
// 查詢結果：driverStatus 的可能值
CU_GET_PROC_ADDRESS_SUCCESS          // 成功
CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND // Driver 中找不到符號（版本太舊）
CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT // 符號存在但 cudaVersion 太舊
```

### 注意事項

- 避免以動態版本（`cuDriverGetVersion`）傳入 `cuGetProcAddress`，可能導致 ABI 不相容
- API signature 改變時（如 `cuCtxCreate_v3` 增加參數），舊 typedef 呼叫新函式會有 UB
- 建議使用編譯時常數 `CUDA_VERSION` 或明確的版本號

---

## Driver API 完整範例

```cpp
int main() {
    int N = 1024;
    size_t size = N * sizeof(float);

    // 初始化
    cuInit(0);

    // 取得裝置
    CUdevice device;
    cuDeviceGet(&device, 0);

    // 建立 Context
    CUcontext context;
    cuCtxCreate(&context, 0, device);

    // 載入 PTX 模組
    CUmodule module;
    cuModuleLoad(&module, "VecAdd.ptx");

    // 分配裝置記憶體
    CUdeviceptr d_A, d_B, d_C;
    cuMemAlloc(&d_A, size);
    cuMemAlloc(&d_B, size);
    cuMemAlloc(&d_C, size);

    // 複製到裝置
    cuMemcpyHtoD(d_A, h_A, size);
    cuMemcpyHtoD(d_B, h_B, size);

    // 取得 Kernel handle 並啟動
    CUfunction vecAdd;
    cuModuleGetFunction(&vecAdd, module, "VecAdd");

    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
    void* args[] = { &d_A, &d_B, &d_C, &N };
    cuLaunchKernel(vecAdd,
                   blocksPerGrid, 1, 1,
                   threadsPerBlock, 1, 1,
                   0, 0, args, 0);

    // 清理
    cuMemFree(d_A); cuMemFree(d_B); cuMemFree(d_C);
    cuModuleUnload(module);
    cuCtxDestroy(context);
}
```
