---
title: CUDA Runtime API - 資料型別與核心結構體
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-runtime-api/group__CUDART__TYPES.html
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-07
description: CUDA Runtime API 所有核心資料型別、handle 型別、列舉常數與重要結構體（cudaDeviceProp、cudaFuncAttributes 等）快速參考
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - runtime-api
  - data-types
  - structs
  - cudaDeviceProp
  - nvidia
---

# Data Types & Structures（Section 6.35 + Section 7）

## Handle 型別（不透明指標）

| 型別 | 說明 |
|------|------|
| `cudaStream_t` | Stream handle |
| `cudaEvent_t` | Event handle |
| `cudaGraph_t` | Graph 定義 |
| `cudaGraphExec_t` | Graph 可執行實例 |
| `cudaGraphNode_t` | Graph 節點 |
| `cudaMemPool_t` | Stream-ordered 記憶體池 |
| `cudaExternalMemory_t` | 外部記憶體匯入 handle |
| `cudaExternalSemaphore_t` | 外部信號量 handle |
| `cudaTextureObject_t` | Texture object（64-bit） |
| `cudaSurfaceObject_t` | Surface object（64-bit） |
| `cudaArray_t` | CUDA Array |
| `cudaMipmappedArray_t` | Mipmap Array |

---

## 基本向量型別

```cpp
// CUDA 內建向量型別（2/3/4 分量）
int2    make_int2(int x, int y);
int3    make_int3(int x, int y, int z);
int4    make_int4(int x, int y, int z, int w);
float2  make_float2(float x, float y);
float3  make_float3(float x, float y, float z);
float4  make_float4(float x, float y, float z, float w);
uchar4  make_uchar4(unsigned char x, y, z, w);
// ... 同理有 uint, long, double, short 版本

// dim3：kernel launch 維度
dim3 grid(16, 16, 1);    // = make_uint3(16,16,1)
dim3 block(32, 32, 1);
```

---

## 重要列舉常數

### cudaError_t（錯誤碼）

```cpp
cudaSuccess                  // 0 = 成功
cudaErrorInvalidValue        // 1 = 無效參數
cudaErrorMemoryAllocation    // 2 = 記憶體分配失敗
cudaErrorInitializationError // 3 = 初始化失敗
cudaErrorNoDevice            // 100 = 無 CUDA device
cudaErrorInsufficientDriver  // 35 = Driver 版本不足
cudaErrorInvalidDeviceFunction // 98 = Kernel 不適用此裝置
cudaErrorLaunchFailure       // 719 = Kernel 執行時錯誤
cudaErrorIllegalAddress      // 777 = GPU 記憶體存取違規
cudaErrorAssert              // 710 = __assert__ 觸發
```

### cudaMemcpyKind（複製方向）

| 值 | 說明 |
|----|------|
| `cudaMemcpyHostToHost` | H→H |
| `cudaMemcpyHostToDevice` | H→D |
| `cudaMemcpyDeviceToHost` | D→H |
| `cudaMemcpyDeviceToDevice` | D→D |
| `cudaMemcpyDefault` | 自動依指標屬性判斷（需 Unified Addressing） |

### cudaMemoryType

| 值 | 說明 |
|----|------|
| `cudaMemoryTypeUnregistered` | 未固定的一般 host 記憶體 |
| `cudaMemoryTypeHost` | Pinned host 記憶體 |
| `cudaMemoryTypeDevice` | Device 記憶體 |
| `cudaMemoryTypeManaged` | Managed（Unified）記憶體 |

---

## cudaDeviceProp（重要欄位）

> 完整說明見 [[CUDA-RuntimeAPI-02-DeviceManagement]]

```cpp
struct cudaDeviceProp {
    // ── 識別 ──
    char name[256];
    cudaUUID_t uuid;
    int major, minor;                      // Compute Capability

    // ── 記憶體 ──
    size_t totalGlobalMem;
    size_t sharedMemPerBlock;              // 48 KB（CC < 7.0）
    size_t sharedMemPerMultiprocessor;     // 最大 shared memory/SM
    int    regsPerBlock;                   // 65536
    size_t l2CacheSize;
    size_t totalConstMem;                  // 65536 bytes
    int    memoryBusWidth;                 // bits
    int    memoryClockRate;                // kHz

    // ── 執行 ──
    int    multiProcessorCount;
    int    maxThreadsPerMultiProcessor;    // 2048（CC 8.0）
    int    maxThreadsPerBlock;             // 1024
    int    maxThreadsDim[3];              // block 各維度最大值
    int    maxGridSize[3];                // grid 各維度最大值
    int    warpSize;                       // 32

    // ── 硬體功能 ──
    int    canMapHostMemory;               // Zero-Copy 支援
    int    unifiedAddressing;             // Unified Addressing
    int    managedMemory;                 // Managed Memory
    int    concurrentManagedAccess;       // CPU+GPU 同時存取 Managed
    int    cooperativeLaunch;             // Cooperative Kernel
    int    asyncEngineCount;              // 同時 DMA 引擎數（2 = 雙向）
    int    multiGpuBoardGroupID;          // NVLink 群組
    int    persistingL2CacheMaxSize;       // 最大持久 L2 快取
    int    accessPolicyMaxWindowSize;      // L2 Policy 最大範圍

    // ── 其他 ──
    int    clockRate;                      // 核心時脈 kHz
    int    pciBusID, pciDeviceID, pciDomainID;
    int    tccDriver;                      // TCC 模式（Windows）
    int    computeMode;                    // cudaComputeMode*
};
```

---

## cudaFuncAttributes（Kernel 屬性）

```cpp
struct cudaFuncAttributes {
    size_t sharedSizeBytes;      // 靜態 shared memory 使用量
    size_t constSizeBytes;       // constant memory 使用量
    size_t localSizeBytes;       // local memory 使用量（spill）
    int    maxThreadsPerBlock;   // 此 kernel 允許的最大 blockSize
    int    numRegs;              // 每 thread 暫存器數
    int    ptxVersion;           // PTX 版本（e.g. 80 = PTX 8.0）
    int    binaryVersion;        // cubin CC（e.g. 80 = CC 8.0）
    int    cacheModeCA;          // 是否啟用 Cache All
    int    maxDynamicSharedSizeBytes;    // opt-in 動態 shared 上限
    int    preferredShmemCarveout;       // 偏好 shared/L1 分割（%）
};
```

---

## cudaPointerAttributes（指標屬性）

```cpp
struct cudaPointerAttributes {
    cudaMemoryType type;    // 記憶體類型
    int device;             // 所在 device（-1 = host）
    void* devicePointer;    // device 端可用指標
    void* hostPointer;      // host 端可用指標
};
```

```cpp
// 查詢任意指標屬性（Unified Addressing）
cudaPointerAttributes attrs;
cudaPointerGetAttributes(&attrs, ptr);
```

---

## cudaAccessPolicyWindow（L2 Cache 持久化）

```cpp
struct cudaAccessPolicyWindow {
    void*            base_ptr;     // 記憶體範圍起始
    size_t           num_bytes;    // 範圍大小
    float            hitRatio;     // 持久快取命中比例（0.0–1.0）
    cudaAccessProperty hitProp;    // cudaAccessPropertyPersisting/Streaming
    cudaAccessProperty missProp;   // 未命中時的存取屬性
};
```

---

## cudaMemPoolProps（記憶體池屬性）

```cpp
struct cudaMemPoolProps {
    cudaMemAllocationType    allocType;    // cudaMemAllocationTypePinned
    cudaMemAllocationHandleType handleTypes; // IPC handle 類型
    cudaMemLocation          location;    // {cudaMemLocationTypeDevice, deviceId}
    void*                    win32SecurityAttributes;  // Windows only
    unsigned char            reserved[64];
};
```

---

## cudaResourceDesc

```cpp
struct cudaResourceDesc {
    cudaResourceType resType;  // Array / MipmappedArray / Linear / Pitch2D
    union {
        struct { cudaArray_t array; } array;
        struct { cudaMipmappedArray_t mipmap; } mipmap;
        struct {
            void* devPtr;
            cudaChannelFormatDesc desc;
            size_t sizeInBytes;
        } linear;
        struct {
            void* devPtr;
            cudaChannelFormatDesc desc;
            size_t width, height, pitchInBytes;
        } pitch2D;
    } res;
};
```

---

## cudaTextureDesc

```cpp
struct cudaTextureDesc {
    cudaTextureAddressMode addressMode[3]; // U/V/W 邊界模式
    cudaTextureFilterMode  filterMode;     // Point / Linear
    cudaTextureReadMode    readMode;       // ElementType / NormalizedFloat
    int                    sRGB;           // sRGB gamma 轉換
    float                  borderColor[4]; // Border 顏色（AddressModeBorder）
    int                    normalizedCoords; // 1 = 正規化座標 [0,1]
    unsigned int           maxAnisotropy;  // 各向異性過濾最大值（1-16）
    cudaTextureFilterMode  mipmapFilterMode;
    float                  mipmapLevelBias;
    float                  minMipmapLevelClamp;
    float                  maxMipmapLevelClamp;
    int                    disableTrilinearOptimization;
    int                    seamlessCubemap;  // Cubemap 無縫採樣
};
```

---

## cudaChannelFormatDesc

```cpp
struct cudaChannelFormatDesc {
    int x, y, z, w;             // 各通道位元數（e.g. 32,0,0,0 = float1）
    cudaChannelFormatKind f;    // Signed / Unsigned / Float / NV12
};

// 便利建構函式
cudaChannelFormatDesc d = cudaCreateChannelDesc<float>();     // 32,0,0,0,Float
cudaChannelFormatDesc d = cudaCreateChannelDesc<float4>();    // 32,32,32,32,Float
cudaChannelFormatDesc d = cudaCreateChannelDesc<uchar4>();    // 8,8,8,8,Unsigned
cudaChannelFormatDesc d = cudaCreateChannelDesc(8,8,8,8, cudaChannelFormatKindUnsigned);
```

---

## cudaExtent / cudaPitchedPtr

```cpp
// 3D 大小描述
cudaExtent make_cudaExtent(size_t w, size_t h, size_t d);
//  d=0 → 2D Array；d>0 → 3D Array

// Pitched 記憶體描述
cudaPitchedPtr make_cudaPitchedPtr(void* d, size_t p, size_t xsz, size_t ysz);
// p = pitch（行位元組數，含 padding）

// 3D 位置
cudaPos make_cudaPos(size_t x, size_t y, size_t z);
```

---

## 常用 Flag 常數快速查

| 常數 | 值 | 用途 |
|------|----|------|
| `cudaStreamDefault` | 0x0 | 預設 stream（blocking） |
| `cudaStreamNonBlocking` | 0x1 | Non-blocking stream |
| `cudaEventDefault` | 0x0 | 預設 event |
| `cudaEventBlockingSync` | 0x1 | CPU blocking sync |
| `cudaEventDisableTiming` | 0x2 | 停用計時（效能較佳） |
| `cudaEventInterprocess` | 0x4 | IPC event |
| `cudaHostAllocDefault` | 0x0 | 普通 Pinned |
| `cudaHostAllocWriteCombined` | 0x4 | Write-Combined（PCIe 優化） |
| `cudaHostAllocMapped` | 0x2 | Zero-Copy 映射 |
| `cudaHostAllocPortable` | 0x1 | 多 device 共用 |
| `cudaMemAttachGlobal` | 0x1 | Managed 全域可見 |
| `cudaMemAttachHost` | 0x2 | Managed 僅 host 可見 |
| `cudaGraphInstantiateFlagAutoFreeOnLaunch` | 0x1 | Graph launch 後自動釋放舊版 |
