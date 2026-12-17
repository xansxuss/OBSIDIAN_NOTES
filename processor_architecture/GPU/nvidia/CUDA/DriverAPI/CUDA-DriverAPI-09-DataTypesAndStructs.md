---
title: CUDA Driver API - 資料型別與結構體
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-driver-api/group__CUDA__TYPES.html
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-08
description: Driver API 的 handle 型別、_v* 版本化結構、Launch 屬性、Memcpy 描述結構與常用旗標速查
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - driver-api
  - data-types
  - structs
  - nvidia
---

# Data Types（6.1）與 Data Structures（Section 7，共 68 個）

> Runtime 對照：[[CUDA-RuntimeAPI-09-DataTypesAndStructs]]

## Handle 型別

| 型別 | 說明 | Runtime 對應 |
|------|------|--------------|
| `CUdevice` | 裝置序號（int） | `int device` |
| `CUcontext` | Context | （隱含） |
| `CUmodule` / `CUlibrary` | 載入的 module / library | （隱含） |
| `CUfunction` / `CUkernel` | Kernel 函式 | 函式指標 |
| `CUstream` / `CUevent` | Stream / Event | `cudaStream_t` / `cudaEvent_t` |
| `CUdeviceptr` | Device 位址（**整數，非指標**） | `void*` |
| `CUgraph` / `CUgraphExec` / `CUgraphNode` | Graph | `cudaGraph_t` 等 |
| `CUmemoryPool` | Stream-ordered pool | `cudaMemPool_t` |
| `CUmemGenericAllocationHandle` | VMM 實體配置 | 無 |
| `CUgreenCtx` | Green Context | 無 |
| `CUtexObject` / `CUsurfObject` | Texture / Surface object | 同名概念 |
| `CUarray` / `CUmipmappedArray` | CUDA array | `cudaArray_t` |
| `CUexternalMemory` / `CUexternalSemaphore` | 外部資源 | 同名概念 |

> `CUdeviceptr` 是整數，把它當指標運算要先轉型：`(CUdeviceptr)((char*)p + off)`；傳給 kernel 時 `args[i] = &dptr`。

## `_v*` 版本化型別

Driver API 為相容性保留舊結構，新版加後綴。**同一資源的整個生命週期必須用同一版本**（見 [[CUDA-DriverAPI-01-ConceptsAndBehavior]]）。

| 目前版本 | 舊版 / 備註 |
|----------|-------------|
| `CUDA_MEMCPY2D_v2` | v1 使用 32-bit 大小欄位 |
| `CUDA_MEMCPY3D_v2` | 同上 |
| `CUDA_ARRAY_DESCRIPTOR_v2` / `CUDA_ARRAY3D_DESCRIPTOR_v2` | |
| `CUDA_KERNEL_NODE_PARAMS_v1 / v2 / v3` | v2 增加 `CUkernel kern` 與 `CUcontext ctx`；v3 供 `cuGraphAddNode` |
| `CUDA_MEM_ALLOC_NODE_PARAMS_v1 / v2` | |
| `CUDA_HOST_NODE_PARAMS_v1 / v2` | |
| `CUDA_MEMSET_NODE_PARAMS_v1 / v2` | v2 增加 `ctx` |
| `CUDA_EXT_SEM_SIGNAL/WAIT_NODE_PARAMS_v1 / v2` | |
| `CUmemPoolProps_v1`、`CUmemAllocationProp_v1`、`CUmemLocation_v1` | |

## 核心結構

### Memcpy 描述

```cpp
typedef struct CUDA_MEMCPY2D_st {
    size_t srcXInBytes, srcY;
    CUmemorytype srcMemoryType;      // HOST / DEVICE / ARRAY / UNIFIED
    const void*  srcHost;
    CUdeviceptr  srcDevice;
    CUarray      srcArray;
    size_t       srcPitch;
    size_t dstXInBytes, dstY;
    CUmemorytype dstMemoryType;
    void*        dstHost;
    CUdeviceptr  dstDevice;
    CUarray      dstArray;
    size_t       dstPitch;
    size_t WidthInBytes, Height;
} CUDA_MEMCPY2D;
```

務必先 `= {}` 清零，再填上 **對應 memory type 的那一組欄位**；另一組欄位若殘留垃圾值，在 UVA 下可能被誤判。`CUDA_MEMCPY3D` 多出 `Depth`、`srcZ/dstZ`、`srcHeight/dstHeight`；`CUDA_MEMCPY3D_PEER` 另含 context 欄位。

### Launch 設定（CUDA 12.0+）

```cpp
typedef struct CUlaunchConfig_st {
    unsigned gridDimX, gridDimY, gridDimZ;
    unsigned blockDimX, blockDimY, blockDimZ;
    unsigned sharedMemBytes;
    CUstream hStream;
    CUlaunchAttribute* attrs;
    unsigned numAttrs;
} CUlaunchConfig;
```

| `CUlaunchAttributeID` | 作用 |
|-----------------------|------|
| `ACCESS_POLICY_WINDOW` | 此次 launch 的 L2 policy |
| `COOPERATIVE` | 以 cooperative 模式啟動 |
| `CLUSTER_DIMENSION` | Thread block cluster 大小（CC 9.0+） |
| `CLUSTER_SCHEDULING_POLICY_PREFERENCE` | cluster 排程偏好 |
| `PRIORITY` | 此次 launch 的優先權 |
| `PROGRAMMATIC_STREAM_SERIALIZATION` | Programmatic dependent launch |
| `PROGRAMMATIC_EVENT` | 提前觸發相依 kernel |
| `SYNCHRONIZATION_POLICY` | 同步策略（spin / yield / block） |
| `MEM_SYNC_DOMAIN` / `MEM_SYNC_DOMAIN_MAP` | 記憶體同步 domain（降低 fence 成本） |
| `LAUNCH_COMPLETION_EVENT` | launch 完成時記錄 event |

### 存取策略窗口

```cpp
typedef struct CUaccessPolicyWindow_st {
    void*  base_ptr;
    size_t num_bytes;
    float  hitRatio;               // 0.0–1.0
    CUaccessProperty hitProp;      // NORMAL / STREAMING / PERSISTING
    CUaccessProperty missProp;
} CUaccessPolicyWindow;
```

### 記憶體配置屬性（VMM / Pool）

| 結構 | 重點欄位 |
|------|----------|
| `CUmemAllocationProp` | `type`、`requestedHandleTypes`、`location`、`allocFlags`（compression、RDMA） |
| `CUmemLocation` | `type`（DEVICE / HOST / HOST_NUMA…）、`id` |
| `CUmemAccessDesc` | `location`、`flags`（NONE / READ / READWRITE） |
| `CUmemPoolProps` | `allocType`、`handleTypes`、`location`、`maxSize` |
| `CUmemFabricHandle` | 64 bytes，Fabric 跨節點共享 |
| `CUmulticastObjectProp` | `numDevices`、`size`、`handleTypes` |

### Texture / Resource 描述

| 結構 | 說明 |
|------|------|
| `CUDA_RESOURCE_DESC` | `resType`（ARRAY / MIPMAPPED_ARRAY / LINEAR / PITCH2D）+ union |
| `CUDA_TEXTURE_DESC` | 位址模式、filter、flags、anisotropy、mipmap、border color |
| `CUDA_RESOURCE_VIEW_DESC` | 重新詮釋格式、子範圍 |
| `CUtensorMap` | TMA 描述子（128 bytes，64-byte 對齊） |

### 裝置資源（Green Context）

| 結構 | 說明 |
|------|------|
| `CUdevResource` | 資源容器，`type` 為 `CU_DEV_RESOURCE_TYPE_SM` 時帶 `CUdevSmResource` |
| `CUdevSmResource` | `smCount` |
| `CUexecAffinityParam` / `CUexecAffinitySmCount` | 舊式 execution affinity（限制 context 可用 SM 數），為 `cuCtxCreate_v3` 所用 |

### 其他

| 結構 | 說明 |
|------|------|
| `CUipcMemHandle` / `CUipcEventHandle` | 64 bytes 的 IPC handle |
| `CUgraphExecUpdateResultInfo` | `cuGraphExecUpdate` 失敗原因 |
| `CUgraphEdgeData` | 邊的 port 與類型 |
| `CUeglFrame` | EGLImage 映射後的 frame 描述 |
| `CUasyncNotificationInfo` | 非同步通知（如裝置 OOM 回呼）資訊 |
| `CUctxCigParam` / `CUctxCreateParams` | CIG（Compute In Graphics）與 context 建立參數 |
| `CUstreamBatchMemOpParams` | 批次 stream memory op 的 union |
| `CUdevprop` | **DEPRECATED** 的舊裝置屬性（對應 `cuDeviceGetProperties`） |

## 常用列舉 / Flag 速查

| 常數 | 說明 |
|------|------|
| `CU_STREAM_DEFAULT = 0` / `CU_STREAM_NON_BLOCKING = 1` | Stream 旗標 |
| `CU_EVENT_DISABLE_TIMING` / `BLOCKING_SYNC` / `INTERPROCESS` | Event 旗標 |
| `CU_MEMORYTYPE_HOST / DEVICE / ARRAY / UNIFIED` | 記憶體類型 |
| `CU_MEM_ATTACH_GLOBAL / HOST / SINGLE` | Managed memory 可見性 |
| `CU_MEM_ADVISE_SET_READ_MOSTLY` 等 | `cuMemAdvise` 提示 |
| `CU_CTX_SCHED_*` | Context 排程旗標 |
| `CU_FUNC_CACHE_PREFER_NONE / SHARED / L1 / EQUAL` | L1 / Shared 偏好 |
| `CU_LIMIT_STACK_SIZE / PRINTF_FIFO_SIZE / MALLOC_HEAP_SIZE / PERSISTING_L2_CACHE_SIZE` | `cuCtxSetLimit` 目標 |
| `CU_GRAPH_NODE_TYPE_*` | Graph 節點種類 |
| `CUDA_ERROR_*` | 錯誤碼（對應 Runtime 的 `cudaError*`，但數值不完全相同） |

## Runtime ↔ Driver 錯誤碼

`CUresult` 與 `cudaError_t` 大多數數值相同，但 **不保證完全一致**；跨界轉換請用文字比對或 `cuGetErrorName`，不要直接強制轉型。
