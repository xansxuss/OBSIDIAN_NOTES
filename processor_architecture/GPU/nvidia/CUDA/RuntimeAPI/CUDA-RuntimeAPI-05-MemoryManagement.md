---
title: CUDA Runtime API - Memory Management
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-runtime-api/group__CUDART__MEMORY.html
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-07
description: CUDA 記憶體分配（Device/Host/Managed/Pitched/Array）、記憶體複製、Stream-ordered 分配器、Unified Addressing 與 Peer Access
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - runtime-api
  - memory
  - cudaMalloc
  - unified-memory
  - peer-access
  - nvidia
---

# Memory Management (6.11-6.15)

## 裝置記憶體分配（6.11）

### 線性記憶體

```cpp
// 基本分配
void* d_ptr;
cudaMalloc(&d_ptr, size);         // 在當前 device 分配
cudaFree(d_ptr);

// 2D Pitched 分配（確保行對齊，利於 2D coalescing）
size_t pitch;
float* d_2d;
cudaMallocPitch(&d_2d, &pitch, width * sizeof(float), height);
// pitch 是實際的行位元組數（≥ width * sizeof(float)，已對齊）

// 存取：element[row][col] = d_2d[row * pitch/sizeof(float) + col]
// 或用 cudaMemcpy2D 複製

cudaFree(d_2d);

// 3D 分配
cudaExtent extent = make_cudaExtent(width, height, depth);
cudaPitchedPtr devPitchedPtr;
cudaMalloc3D(&devPitchedPtr, extent);
// devPitchedPtr.ptr, .pitch, .xsize, .ysize
```

### Pinned（Page-locked）Host 記憶體

```cpp
// 分配 Pinned Memory（DMA 傳輸更快，~12 GB/s on PCIe x16 Gen3）
void* h_ptr;
cudaMallocHost(&h_ptr, size);     // 等同 cudaHostAlloc(h_ptr, size, cudaHostAllocDefault)
cudaFreeHost(h_ptr);

// 進階：cudaHostAlloc flags
cudaHostAlloc(&h_ptr, size, cudaHostAllocDefault);     // 標準 Pinned
cudaHostAlloc(&h_ptr, size, cudaHostAllocWriteCombined); // Write-Combined：CPU 寫入快，讀取慢
cudaHostAlloc(&h_ptr, size, cudaHostAllocMapped);       // Zero-Copy：直接 device 存取 host 記憶體
cudaHostAlloc(&h_ptr, size, cudaHostAllocPortable);     // 多 GPU 下所有 device 都可用

// Register 已存在的 Host 記憶體為 Pinned（不複製）
cudaHostRegister(ptr, size, cudaHostRegisterDefault);
cudaHostUnregister(ptr);

// 取得 Mapped Host Memory 的 Device 端指標（Zero-Copy 用）
void* d_zero_copy;
cudaHostGetDevicePointer(&d_zero_copy, h_mapped_ptr, 0);
```

---

## 記憶體複製

```cpp
// Host ↔ Device（同步版）
cudaMemcpy(dst, src, size, cudaMemcpyHostToDevice);
cudaMemcpy(dst, src, size, cudaMemcpyDeviceToHost);
cudaMemcpy(dst, src, size, cudaMemcpyDeviceToDevice);
cudaMemcpy(dst, src, size, cudaMemcpyHostToHost);
cudaMemcpy(dst, src, size, cudaMemcpyDefault); // 自動判斷（Unified Addressing）

// 非同步版（需 Pinned Host Memory 才能真正非同步）
cudaMemcpyAsync(dst, src, size, cudaMemcpyHostToDevice, stream);

// 2D 複製
cudaMemcpy2D(dst, dpitch, src, spitch, width, height, kind);
cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, height, kind, stream);

// 2D Array 複製
cudaMemcpy2DToArray(array, wOffset, hOffset, src, spitch, width, height, kind);
cudaMemcpy2DFromArray(dst, dpitch, array, wOffset, hOffset, width, height, kind);

// 3D 複製（cudaMemcpy3DParms）
struct cudaMemcpy3DParms p = {};
p.srcPtr = make_cudaPitchedPtr(h_src, pitch, w, h);
p.dstPtr = devPitchedPtr;
p.extent = make_cudaExtent(w, h, d);
p.kind   = cudaMemcpyHostToDevice;
cudaMemcpy3D(&p);
```

### Memset

```cpp
cudaMemset(d_ptr, 0, size);                      // 填充為 0（byte-wise）
cudaMemsetAsync(d_ptr, 0, size, stream);
cudaMemset2D(d_ptr, pitch, 0, width, height);
cudaMemset3D(devPitchedPtr, 0, extent);
```

---

## Managed（Unified）Memory（CUDA 6.0+）

```cpp
// 分配統一記憶體（CPU & GPU 共用同一虛擬位址）
float* um_ptr;
cudaMallocManaged(&um_ptr, size, cudaMemAttachGlobal);  // 預設
cudaMallocManaged(&um_ptr, size, cudaMemAttachHost);     // 初始附著 CPU
cudaFree(um_ptr);  // 與 cudaMalloc 相同釋放方式

// 預取到指定 device（避免 page fault）
cudaMemPrefetchAsync(um_ptr, size, device_id, stream);    // 預取到 GPU
cudaMemPrefetchAsync(um_ptr, size, cudaCpuDeviceId, stream); // 預取到 CPU

// 給 runtime 提示存取模式
cudaMemAdvise(um_ptr, size, cudaMemAdviseSetReadMostly, device);     // 大多讀取
cudaMemAdvise(um_ptr, size, cudaMemAdviseSetPreferredLocation, device); // 偏好 GPU
cudaMemAdvise(um_ptr, size, cudaMemAdviseSetAccessedBy, device);     // 只有這個 device 讀
cudaMemAdvise(um_ptr, size, cudaMemAdviseUnsetReadMostly, device);   // 取消 ReadMostly
```

---

## Stream-Ordered Memory Allocator（6.13，CUDA 11.2+）

```cpp
// 在 stream 順序中非同步分配（不保證立即可用，但在 stream 中排隊後的操作可用）
void* d_ptr;
cudaMallocAsync(&d_ptr, size, stream);
// 在 stream 中使用 d_ptr...
kernel<<<grid, block, 0, stream>>>(d_ptr, n);
cudaFreeAsync(d_ptr, stream);  // 在相同 stream 中釋放

// 記憶體池操作
cudaMemPool_t pool;
cudaDeviceGetDefaultMemPool(&pool, device);

// 查詢/設定池屬性
size_t threshold = 64 * 1024 * 1024;  // 64 MB
cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold);

// 裁切（釋放未使用的空間回 OS）
cudaMemPoolTrimTo(pool, 0);

// 自訂 pool
cudaMemPoolProps props = {};
props.allocType     = cudaMemAllocationTypePinned;
props.location.type = cudaMemLocationTypeDevice;
props.location.id   = device;
cudaMemPool_t myPool;
cudaMemPoolCreate(&myPool, &props);
cudaMallocFromPoolAsync(&d_ptr, size, myPool, stream);
cudaMemPoolDestroy(myPool);
```

---

## Unified Addressing（6.14）

CUDA 4.0+ 在 64-bit 平台上，CPU 與 GPU 位址空間統一：

```cpp
// 查詢指標所在位置與屬性
cudaPointerAttributes attr;
cudaPointerGetAttributes(&attr, ptr);
// attr.type: cudaMemoryTypeHost / Device / Managed / Unregistered
// attr.device: 所在 device
// attr.devicePointer: device 端對應的指標
// attr.hostPointer: host 端對應的指標
```

### cudaMemcpyDefault

```cpp
// 使用 cudaMemcpyDefault 時，runtime 根據 Unified Addressing 自動判斷方向
cudaMemcpy(dst, src, size, cudaMemcpyDefault);
```

---

## Peer Device Memory Access（6.15，P2P）

```cpp
// 查詢 P2P 存取支援
int canAccess;
cudaDeviceCanAccessPeer(&canAccess, srcDevice, dstDevice);

// 啟用 P2P 存取（允許 srcDevice 存取 dstDevice 的記憶體）
cudaSetDevice(srcDevice);
cudaDeviceEnablePeerAccess(dstDevice, 0 /*flags*/);

// P2P 記憶體複製
cudaMemcpyPeer(d_dst, dstDevice, d_src, srcDevice, size);
cudaMemcpyPeerAsync(d_dst, dstDevice, d_src, srcDevice, size, stream);

// 停用 P2P
cudaDeviceDisablePeerAccess(dstDevice);
```

---

## 記憶體資訊查詢

```cpp
// 查詢 device 可用記憶體
size_t free, total;
cudaMemGetInfo(&free, &total);
printf("Free: %.1f MB / Total: %.1f MB\n",
       free / 1e6, total / 1e6);
```

---

## 記憶體類型速查

| 類型 | 分配 API | 存取者 | 特性 |
|------|---------|--------|------|
| Device Memory | `cudaMalloc` | GPU only | 高頻寬，~898 GB/s（V100 HBM2） |
| Pitched Memory | `cudaMallocPitch` | GPU only | 2D 行對齊，利於 coalescing |
| Pinned Memory | `cudaMallocHost` | CPU + DMA | PCIe DMA ~12 GB/s，不可換頁 |
| Write-Combined | `cudaHostAllocWriteCombined` | CPU(W) + DMA | CPU 寫快，讀慢；PCIe 傳輸快 |
| Zero-Copy | `cudaHostAllocMapped` | CPU + GPU | 透過 PCIe 直接存取，小量資料 |
| Managed Memory | `cudaMallocManaged` | CPU + GPU | 自動遷移，開發方便 |
| Stream-Ordered | `cudaMallocAsync` | GPU | 池管理，低分配延遲 |
| Array | `cudaMallocArray` | GPU (Tex) | Texture cache 優化，2D/3D 空間局部性 |
