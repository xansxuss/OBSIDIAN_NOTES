---
title: CUDA Virtual Memory Management（Ch10）
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/index.html#virtual-memory-management
author: NVIDIA
published: 2024-08-01
created: 2026-11-07
description: 解耦實體記憶體與虛擬位址的 VMM API，支援跨裝置連續 VA、IPC 共用、可壓縮記憶體與動態 resize。
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - virtual-memory
  - VMM
  - cuMemCreate
  - driver-API
---

## 概覽

**Virtual Memory Management（VMM）** 在 CUDA 10.2 引入（Driver API），讓應用程式直接管理 GPU 的 Unified Virtual Address Space：

- 將**實體記憶體（Physical Memory）**與**虛擬位址（VA）**分離管理
- 不用 `cudaMalloc` 一次配置固定大小 — 可動態調整（realloc 語義）
- 精細控制哪些 allocation 分享給哪些 Peer Device（取代 `cudaEnablePeerAccess` 全域映射）
- 支援 IPC、OpenGL/Vulkan interop、可壓縮記憶體（Compressible Memory）

> 需要系統支援 UVA（Unified Virtual Address）

## API 流程

```
1. 查詢支援 → cuDeviceGetAttribute
2. 配置實體記憶體 → cuMemCreate
3. 保留 VA 範圍 → cuMemAddressReserve
4. 建立映射 → cuMemMap
5. 設定存取權限 → cuMemSetAccess
   ---- 使用 ----
6. 解除映射 → cuMemUnmap
7. 釋放 VA → cuMemAddressFree
8. 釋放實體記憶體 → cuMemRelease
```

### 步驟一：查詢支援

```c
int deviceSupportsVmm;
cuDeviceGetAttribute(&deviceSupportsVmm,
    CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device);
```

### 步驟二：配置實體記憶體（`cuMemCreate`）

```c
CUmemGenericAllocationHandle allocatePhysicalMemory(int device, size_t size) {
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device;

    // 對齊到 granularity
    size_t granularity;
    cuMemGetAllocationGranularity(&granularity, &prop,
                                  CU_MEM_ALLOC_GRANULARITY_MINIMUM);
    size_t padded_size = ROUND_UP(size, granularity);

    CUmemGenericAllocationHandle allocHandle;
    cuMemCreate(&allocHandle, padded_size, &prop, 0);
    return allocHandle;
}
```

> `cuMemCreate` 回傳的是 **handle**，不是指標，不能直接使用

### 步驟三：保留 VA 範圍

```c
CUdeviceptr ptr;
// alignment = 0 表示使用預設對齊
cuMemAddressReserve(&ptr, size, 0, 0, 0);
```

### 步驟四：建立映射

```c
// ptr: 保留的 VA 起始位址
// allocHandle: cuMemCreate 回傳的 handle
cuMemMap(ptr, size, 0, allocHandle, 0);
```

### 步驟五：設定存取權限

```c
void setAccessOnDevice(int device, CUdeviceptr ptr, size_t size) {
    CUmemAccessDesc accessDesc = {};
    accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    accessDesc.location.id = device;
    accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    cuMemSetAccess(ptr, size, &accessDesc, 1);
}
```

## 進階功能

### IPC 跨程序共用

```c
// 配置時指定 handle type（Linux 用 file descriptor）
#if defined(__linux__)
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
#else
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_WIN32;
    prop.win32HandleMetaData = /* LPSECURITYATTRIBUTES */;
#endif

// 匯出
CUmemShareableHandle shareableHandle;
cuMemExportToShareableHandle(&shareableHandle, allocHandle, handleType, 0);

// 匯入（另一個 process）
cuMemImportFromShareableHandle(&allocHandle, shareableHandle, handleType);
```

### 可壓縮記憶體（Compressible Memory）

適合不規則稀疏資料，節省 DRAM bandwidth 與 L2 容量：

```c
// 查詢支援
int compressionSupported = 0;
cuDeviceGetAttribute(&compressionSupported,
    CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED, device);

// 配置時啟用
prop.allocFlags.compressionType = CU_MEM_ALLOCATION_COMP_GENERIC;
cuMemCreate(&allocHandle, padded_size, &prop, 0);

// 驗證是否真的取得壓縮記憶體（HW 資源有限可能拿不到）
CUmemAllocationPropPrivate allocationProp = {};
cuMemGetAllocationPropertiesFromHandle(&allocationProp, allocationHandle);
if (allocationProp.allocFlags.compressionType == CU_MEM_ALLOCATION_COMP_GENERIC) {
    // 成功取得壓縮記憶體
}
```

### Virtual Aliasing（多 VA 映射同一實體記憶體）

```c
// A 和 B 指向同一個實體 allocation
cuMemMap(addrA, size, 0, allocHandle, 0);
cuMemMap(addrB, size, 0, allocHandle, 0);
```

**一致性規則：**
- 同一個 device operation 內透過 A 寫、透過 B 讀 → **Undefined Behavior**
- 兩個 kernel 透過 event 有序，分別透過 A/B 存取 → **合法**

## 動態 Resize（類 realloc）範式

```c
// 擴大 VA：在相鄰位址再保留 & 配置
CUdeviceptr newPtr;
cuMemAddressReserve(&newPtr, newSize, 0, oldPtr + oldSize, 0);
CUmemGenericAllocationHandle newHandle;
cuMemCreate(&newHandle, extraSize, &prop, 0);
cuMemMap(oldPtr + oldSize, extraSize, 0, newHandle, 0);
cuMemSetAccess(oldPtr + oldSize, extraSize, &accessDesc, 1);
```

## VMM vs cudaMalloc 比較

| 特性 | `cudaMalloc` | VMM（`cuMemCreate`）|
|------|-------------|---------------------|
| 位址與記憶體耦合 | 是 | **否**（分離管理）|
| 動態 resize | 需手動 copy | 直接 remap |
| Peer Access | 全域開啟 | **精細到 allocation** |
| IPC | `cudaIpcGetMemHandle` | OS-native handle |
| 可壓縮記憶體 | 不支援 | 支援（CC ≥ 8.0） |
| API 層級 | Runtime API | **Driver API** |

## 相關筆記

- [[CUDA-Programming-Guide-03-ProgrammingInterface]] (cudaMalloc 基礎)
- [[Unified_Memory_by_cuda]] (另一種進階記憶體管理)
- [[CUDA-Programming-Guide-11-StreamOrderedMemory]]
