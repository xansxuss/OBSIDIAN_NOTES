---
title: CUDA Driver API - 記憶體管理
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-driver-api/group__CUDA__MEM.html
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-08
description: cuMemAlloc 系列、Pinned/Managed、Stream-Ordered Allocator、Unified Addressing 與 Peer Context 存取
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - driver-api
  - memory
  - cuMemAlloc
  - unified-addressing
  - p2p
  - nvidia
---

# 記憶體管理（6.13、6.15、6.17、6.31）

> Runtime 對照：[[CUDA-RuntimeAPI-05-MemoryManagement]]；最佳化觀點見 [[CUDA-BestPractices-09-MemoryOptimizations]]、[[unified-memory-vs-manual]]

Driver API 以 `CUdeviceptr`（無號整數，非指標）表示 device 位址，這是和 Runtime 最明顯的型別差異。

## 基本配置與釋放（6.13）

```cpp
CUdeviceptr d;
CU_CHECK(cuMemAlloc(&d, bytes));                 // 實際符號 cuMemAlloc_v2
CU_CHECK(cuMemFree(d));

// 2D 配置：driver 決定 pitch，保證每列對齊（避免 coalescing 問題）
CUdeviceptr dp; size_t pitch;
CU_CHECK(cuMemAllocPitch(&dp, &pitch, widthBytes, height, /*elementSizeBytes=*/16));

size_t freeB, totalB;
CU_CHECK(cuMemGetInfo(&freeB, &totalB));
```

`ElementSizeBytes` 只能是 4、8、16，用於挑選合適的對齊。

## Host 記憶體

```cpp
void* pinned;
CU_CHECK(cuMemAllocHost(&pinned, bytes));              // page-locked，DMA 可直接存取
CU_CHECK(cuMemHostAlloc(&pinned, bytes,
         CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP));
CUdeviceptr dView;
CU_CHECK(cuMemHostGetDevicePointer(&dView, pinned, 0)); // zero-copy 位址
CU_CHECK(cuMemFreeHost(pinned));

// 把既有 malloc 區塊註冊成 pinned（不必重新配置）
CU_CHECK(cuMemHostRegister(buf, bytes, CU_MEMHOSTREGISTER_PORTABLE));
CU_CHECK(cuMemHostUnregister(buf));
```

| Flag | 效果 |
|------|------|
| `CU_MEMHOSTALLOC_PORTABLE` | 所有 context 皆視為 pinned |
| `CU_MEMHOSTALLOC_DEVICEMAP` | 映射進 device 位址空間（zero-copy） |
| `CU_MEMHOSTALLOC_WRITECOMBINED` | Write-combined：host 讀很慢，PCIe 寫較快 |

## 複製（同步與非同步）

```cpp
CU_CHECK(cuMemcpyHtoD(d, h, bytes));
CU_CHECK(cuMemcpyDtoH(h, d, bytes));
CU_CHECK(cuMemcpyDtoD(dDst, dSrc, bytes));

CU_CHECK(cuMemcpyHtoDAsync(d, pinned, bytes, stream));   // 需 pinned 才真正非同步
CU_CHECK(cuMemcpy(dst, src, bytes));                     // UVA 下自動判斷方向（CUdeviceptr 通用）

// 2D / 3D：以描述結構
CUDA_MEMCPY2D c2 = {};
c2.srcMemoryType = CU_MEMORYTYPE_HOST;   c2.srcHost = h;  c2.srcPitch = widthBytes;
c2.dstMemoryType = CU_MEMORYTYPE_DEVICE; c2.dstDevice = dp; c2.dstPitch = pitch;
c2.WidthInBytes = widthBytes; c2.Height = height;
CU_CHECK(cuMemcpy2D(&c2));
```

Memset：`cuMemsetD8 / D16 / D32`、`cuMemsetD2D8/16/32`，皆有 `Async` 版。

## Managed（Unified）Memory

```cpp
CUdeviceptr m;
CU_CHECK(cuMemAllocManaged(&m, bytes, CU_MEM_ATTACH_GLOBAL));

CU_CHECK(cuMemPrefetchAsync(m, bytes, dev, stream));           // 預取到 GPU
CU_CHECK(cuMemPrefetchAsync(m, bytes, CU_DEVICE_CPU, stream)); // 預取回 CPU
CU_CHECK(cuMemAdvise(m, bytes, CU_MEM_ADVISE_SET_READ_MOSTLY, dev));
CU_CHECK(cuMemAdvise(m, bytes, CU_MEM_ADVISE_SET_PREFERRED_LOCATION, dev));
CU_CHECK(cuMemAdvise(m, bytes, CU_MEM_ADVISE_SET_ACCESSED_BY, dev));
```

| Advise | 用途 |
|--------|------|
| `READ_MOSTLY` | 允許多處唯讀副本，避免來回遷移 |
| `PREFERRED_LOCATION` | 指定常駐位置 |
| `ACCESSED_BY` | 預先建立某裝置的映射，減少 page fault |

## Stream-Ordered Allocator（6.15，CUDA 11.2+）

配置 / 釋放像 kernel 一樣排入 stream，避免 `cuMemAlloc`/`cuMemFree` 隱含的全域同步。

```cpp
CUdeviceptr p;
CU_CHECK(cuMemAllocAsync(&p, bytes, stream));
// kernel<<<... stream>>>(p);
CU_CHECK(cuMemFreeAsync(p, stream));

// 自訂 pool
CUmemPoolProps props = {};
props.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
props.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
props.location.id = dev;
CUmemoryPool pool;
CU_CHECK(cuMemPoolCreate(&pool, &props));

// 讓 pool 保留記憶體不還給 OS，降低反覆配置成本
cuuint64_t thr = UINT64_MAX;
CU_CHECK(cuMemPoolSetAttribute(pool, CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &thr));
CU_CHECK(cuMemAllocFromPoolAsync(&p, bytes, pool, stream));

CU_CHECK(cuMemPoolTrimTo(pool, 0));      // 手動歸還
CU_CHECK(cuMemPoolDestroy(pool));
```

預設 pool：`cuDeviceGetDefaultMemPool`；目前 pool：`cuDeviceGetMemPool / cuDeviceSetMemPool`。
跨 process 共享：`cuMemPoolExportToShareableHandle` / `cuMemPoolImportFromShareableHandle`。

## IPC 共享

```cpp
CUipcMemHandle h;
CU_CHECK(cuIpcGetMemHandle(&h, d));          // 匯出 process 取得 handle
// 以 pipe / socket 傳 handle 給另一 process
CU_CHECK(cuIpcOpenMemHandle(&mapped, h, CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS));
CU_CHECK(cuIpcCloseMemHandle(mapped));
```

## Unified Addressing（6.17）

64-bit 下 host 與所有 device 共用單一虛擬位址空間，因此可以從指標本身判斷其類型。

```cpp
CUmemorytype type;
CU_CHECK(cuPointerGetAttribute(&type, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, (CUdeviceptr)ptr));
// CU_MEMORYTYPE_HOST / DEVICE / ARRAY / UNIFIED

// 一次查多項屬性
CUpointer_attribute attrs[] = { CU_POINTER_ATTRIBUTE_MEMORY_TYPE, CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL,
                                CU_POINTER_ATTRIBUTE_IS_MANAGED };
void* data[3];
CU_CHECK(cuPointerGetAttributes(3, attrs, data, (CUdeviceptr)ptr));
```

`cuPointerGetAttribute` 還能查：`CONTEXT`、`DEVICE_POINTER`、`HOST_POINTER`、`P2P_TOKENS`、`RANGE_START_ADDR`、`ALLOWED_HANDLE_TYPES`。

## Peer Context Memory Access（6.31）

```cpp
int can = 0;
CU_CHECK(cuDeviceCanAccessPeer(&can, devA, devB));
if (can) {
    CU_CHECK(cuCtxSetCurrent(ctxA));
    CU_CHECK(cuCtxEnablePeerAccess(ctxB, 0));   // flags 必為 0；A 之後可直接存取 B 的記憶體
}
CU_CHECK(cuMemcpyPeer(dstPtr, ctxB, srcPtr, ctxA, bytes));
CU_CHECK(cuMemcpyPeerAsync(dstPtr, ctxB, srcPtr, ctxA, bytes, stream));

int perf;
CU_CHECK(cuDeviceGetP2PAttribute(&perf, CU_DEVICE_P2P_ATTRIBUTE_PERFORMANCE_RANK, devA, devB));
```

- Peer access 是**單向**的，雙向需各啟用一次
- P2P 屬性：`ACCESS_SUPPORTED`、`NATIVE_ATOMIC_SUPPORTED`、`CUDA_ARRAY_ACCESS_SUPPORTED`
- 在有 UVA 的環境下 `cuMemcpy` 已能自動走 P2P，`cuMemcpyPeer` 主要用於明確指定 context

## 記憶體類型比較

| 類型 | 配置 | 特性 |
|------|------|------|
| Device | `cuMemAlloc` | 最快；僅 GPU 可存取 |
| Pitched | `cuMemAllocPitch` | 2D 對齊 |
| Pinned Host | `cuMemAllocHost` / `cuMemHostAlloc` | 可非同步 DMA |
| Mapped (zero-copy) | `DEVICEMAP` | GPU 直接讀 host，走 PCIe |
| Managed | `cuMemAllocManaged` | 自動遷移，可超額訂閱 |
| Stream-ordered | `cuMemAllocAsync` | pool 化，無隱含同步 |
| VMM | `cuMemCreate` + `cuMemMap` | 見 [[CUDA-DriverAPI-05-VirtualMemory]] |
