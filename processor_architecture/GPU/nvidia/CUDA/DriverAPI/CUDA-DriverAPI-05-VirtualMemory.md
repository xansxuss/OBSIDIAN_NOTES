---
title: CUDA Driver API - 虛擬記憶體管理 (VMM) 與 Multicast
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-driver-api/group__CUDA__VA.html
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-08
description: cuMemAddressReserve/cuMemCreate/cuMemMap 低階虛擬記憶體流程、存取權限、跨 process 共享與 Multicast Object
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - driver-api
  - vmm
  - virtual-memory
  - multicast
  - nvlink
  - nvidia
---

# 虛擬記憶體管理 VMM（6.14）與 Multicast（6.16）

> 這是 **Driver API 獨有**的功能，Runtime API 沒有對應介面。與 [[CUDA-DriverAPI-04-MemoryManagement]] 的 `cuMemAlloc` 相比，VMM 把「位址空間」與「實體記憶體」拆開管理。

## 為什麼需要 VMM？

| 需求 | 傳統 `cuMemAlloc` 的問題 | VMM 解法 |
|------|--------------------------|----------|
| 動態成長的 buffer（如 vector、KV cache） | 擴充需重新配置 + 複製，位址改變 | 預留一大段虛擬位址，需要時再映射實體記憶體，**位址不變** |
| 跨 process / 跨 GPU 共享 | IPC handle 功能有限 | 實體配置可匯出成 POSIX fd / Win32 handle / Fabric handle |
| 細緻的存取權限 | 只能全開 | 每個映射區段可指定 per-device 的讀寫權限 |
| 避免 `cudaFree` 隱含同步 | 釋放會同步 | 解除映射不強制同步 |

## 核心流程：Reserve → Create → Map → SetAccess

```cpp
// 0. 查詢 granularity（所有大小都必須是其倍數）
CUmemAllocationProp prop = {};
prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
prop.location.id   = dev;
size_t gran = 0;
CU_CHECK(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
size_t size = ((requested + gran - 1) / gran) * gran;     // 向上對齊

// 1. 預留虛擬位址範圍（尚無實體記憶體）
CUdeviceptr va;
CU_CHECK(cuMemAddressReserve(&va, size, /*alignment=*/0, /*fixedAddr=*/0, 0));

// 2. 建立實體配置（回傳 handle，不是指標）
CUmemGenericAllocationHandle h;
CU_CHECK(cuMemCreate(&h, size, &prop, 0));

// 3. 把實體記憶體映射到虛擬位址
CU_CHECK(cuMemMap(va, size, /*offset=*/0, h, 0));

// 4. 設定存取權限（沒設就不能存取）
CUmemAccessDesc acc = {};
acc.location = prop.location;
acc.flags    = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
CU_CHECK(cuMemSetAccess(va, size, &acc, 1));

// ... 使用 va ...

// 5. 清理（順序相反）
CU_CHECK(cuMemUnmap(va, size));
CU_CHECK(cuMemRelease(h));
CU_CHECK(cuMemAddressFree(va, size));
```

## 動態擴充範例（位址不變）

```cpp
// 已有 [va, va+curSize) 映射；要擴充 extra bytes
CUdeviceptr tail = va + curSize;
CUmemGenericAllocationHandle h2;
CU_CHECK(cuMemCreate(&h2, extra, &prop, 0));
CU_CHECK(cuMemMap(tail, extra, 0, h2, 0));       // 映射到緊接著的虛擬位址
CU_CHECK(cuMemSetAccess(tail, extra, &acc, 1));
// 先前取得的指標依然有效，不需 memcpy
```

前提是當初 `cuMemAddressReserve` 預留得夠大。

## 跨 process / 跨裝置共享

```cpp
// 建立時宣告可匯出的 handle 類型
prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;   // Windows: WIN32 / WIN32_KMT
CU_CHECK(cuMemCreate(&h, size, &prop, 0));

int fd;
CU_CHECK(cuMemExportToShareableHandle(&fd, h, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0));
// 以 Unix domain socket (SCM_RIGHTS) 傳 fd 給另一 process

// 接收端
CUmemGenericAllocationHandle h2;
CU_CHECK(cuMemImportFromShareableHandle(&h2, (void*)(uintptr_t)fd,
                                        CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR));
// 再 Reserve → Map → SetAccess
```

| Handle 類型 | 平台 / 用途 |
|-------------|-------------|
| `POSIX_FILE_DESCRIPTOR` | Linux，同機器 process 間 |
| `WIN32` / `WIN32_KMT` | Windows |
| `FABRIC` | NVLink Fabric（多節點，如 NVSwitch / IMEX） |

## 其他重要 API

| API | 用途 |
|-----|------|
| `cuMemGetAllocationPropertiesFromHandle` | 由 handle 反查屬性 |
| `cuMemGetAccess` | 查某位址對某裝置的存取旗標 |
| `cuMemRetainAllocationHandle` | 由位址取回 handle（參照 +1） |
| `cuMemMapArrayAsync` | 稀疏（sparse）CUDA array / mipmap 映射，使用 `CUarrayMapInfo` |
| `cuMemSetAccess` 可一次傳多個 `CUmemAccessDesc` | 同時授權多張 GPU |

**Compression / RDMA 選項**：`prop.allocFlags.compressionType`（可壓縮記憶體）與 `gpuDirectRDMACapable`（供 GPUDirect RDMA 使用）。

## Multicast Object（6.16，CUDA 12.1+，需 NVSwitch / Hopper）

一個物件對應多張 GPU 的實體記憶體，**一次寫入即廣播（或 reduce）到所有成員**，用於 NVLink SHARP 集合通訊。

```cpp
CUmulticastObjectProp mcProp = {};
mcProp.numDevices  = 4;
mcProp.size        = size;
mcProp.handleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
size_t mcGran;
CU_CHECK(cuMulticastGetGranularity(&mcGran, &mcProp, CU_MULTICAST_GRANULARITY_RECOMMENDED));

CUmemGenericAllocationHandle mc;
CU_CHECK(cuMulticastCreate(&mc, &mcProp));
CU_CHECK(cuMulticastAddDevice(mc, dev));              // 每張 GPU 加入
CU_CHECK(cuMulticastBindMem(mc, 0, physHandle, 0, size, 0));   // 綁定各自的實體記憶體
// 之後 cuMemMap(va, size, 0, mc, 0) → 對 va 寫入即廣播
CU_CHECK(cuMulticastUnbind(mc, dev, 0, size));
```

典型使用者是 NCCL 的 NVLS（NVLink SHARP）演算法。

## 注意事項

- 最小單位為 granularity（常為 2 MB），小配置會浪費；大量小物件請用 stream-ordered pool
- `cuMemSetAccess` 有成本，應批次呼叫、不要逐頁設定
- 映射後的位址可直接當一般 `CUdeviceptr` 傳給 kernel、`cuMemcpy` 等
