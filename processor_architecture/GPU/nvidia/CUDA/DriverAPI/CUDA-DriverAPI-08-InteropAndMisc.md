---
title: CUDA Driver API - Interop、Texture/Surface、Entry Point、Coredump
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-driver-api/group__CUDA__EXTRES__INTEROP.html
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-08
description: 外部資源匯入、Texture/Surface/TensorMap Object、cuGetProcAddress、Coredump 設定、Profiler 與 OpenGL/D3D/EGL 互通
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - driver-api
  - interop
  - texture
  - tensor-map
  - coredump
  - entry-point
  - nvidia
---

# Interop / Texture / 其他（6.20、6.28–6.30、6.32–6.34、6.36–6.43）

> Runtime 對照：[[CUDA-RuntimeAPI-08-InteropAndTexture]]；Texture 硬體概念見 [[Texture_Filtering_Unit]]

## External Resource Interoperability（6.20）

匯入 Vulkan / D3D12 / NvSci 的記憶體與同步原語，流程與 Runtime 版相同但型別為 `CUexternalMemory` 等。

```cpp
CUDA_EXTERNAL_MEMORY_HANDLE_DESC md = {};
md.type      = CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD;
md.handle.fd = vkMemFd;           // fd 所有權在成功匯入後轉移給 CUDA
md.size      = size;

CUexternalMemory em;
CU_CHECK(cuImportExternalMemory(&em, &md));

CUDA_EXTERNAL_MEMORY_BUFFER_DESC bd = {};
bd.offset = 0;  bd.size = size;
CUdeviceptr p;
CU_CHECK(cuExternalMemoryGetMappedBuffer(&p, em, &bd));

// 同步：等 Vulkan 完成 → 算 → 通知 Vulkan
CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS   wp = {};
CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS sp = {};
CU_CHECK(cuWaitExternalSemaphoresAsync(&extSem, &wp, 1, stream));
// ... kernel ...
CU_CHECK(cuSignalExternalSemaphoresAsync(&extSem, &sp, 1, stream));

CU_CHECK(cuDestroyExternalMemory(em));
```

## Texture Object（6.28）與 Surface Object（6.29）

舊的 Texture / Surface **Reference**（6.26、6.27）已標示 DEPRECATED，請用 Object。

```cpp
CUDA_RESOURCE_DESC rd = {};
rd.resType           = CU_RESOURCE_TYPE_ARRAY;
rd.res.array.hArray  = arr;               // 由 cuArrayCreate / cuArray3DCreate 取得

CUDA_TEXTURE_DESC td = {};
td.addressMode[0] = CU_TR_ADDRESS_MODE_CLAMP;
td.addressMode[1] = CU_TR_ADDRESS_MODE_CLAMP;
td.filterMode     = CU_TR_FILTER_MODE_LINEAR;
td.flags          = CU_TRSF_NORMALIZED_COORDINATES;

CUtexObject tex;
CU_CHECK(cuTexObjectCreate(&tex, &rd, &td, nullptr));    // 最後參數：CUDA_RESOURCE_VIEW_DESC
// kernel 參數以 CUtexObject（64-bit）傳入
CU_CHECK(cuTexObjectDestroy(tex));

// Surface：CUDA array 必須用 CUDA_ARRAY3D_SURFACE_LDST 旗標建立
CUsurfObject surf;
CU_CHECK(cuSurfObjectCreate(&surf, &rd));
```

Array 建立：

```cpp
CUDA_ARRAY_DESCRIPTOR ad = {};
ad.Format      = CU_AD_FORMAT_FLOAT;
ad.NumChannels = 1;
ad.Width = w;  ad.Height = h;
CUarray arr;
CU_CHECK(cuArrayCreate(&arr, &ad));
```

## Tensor Map Object（6.30，Hopper CC 9.0+）

TMA（Tensor Memory Accelerator）需要由 host 端建立 `CUtensorMap` 描述子，kernel 以 `__grid_constant__` 參數接收：

```cpp
CUtensorMap map;
cuuint64_t gdim[2]    = { W, H };
cuuint64_t gstride[1] = { W * sizeof(float) };      // 第 1 維以上的 stride（bytes，須 16 的倍數）
cuuint32_t box[2]     = { 64, 64 };                 // 每次搬運的 tile 大小
cuuint32_t estride[2] = { 1, 1 };

CU_CHECK(cuTensorMapEncodeTiled(&map,
        CU_TENSOR_MAP_DATA_TYPE_FLOAT32, /*rank=*/2, (void*)devBase,
        gdim, gstride, box, estride,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
```

另有 `cuTensorMapEncodeIm2col`（卷積用 im2col 模式）與 `cuTensorMapReplaceAddress`（只換基底位址）。這部分在 Runtime API 沒有對應函式，必須透過 Driver API（常以 `cudaGetDriverEntryPoint` 取得）。

## Graphics Interoperability（6.32）與 GL / D3D / VDPAU / EGL（6.38–6.43）

```cpp
CUgraphicsResource res;
CU_CHECK(cuGraphicsGLRegisterBuffer(&res, glBuf, CU_GRAPHICS_REGISTER_FLAGS_WRITE_DISCARD));
CU_CHECK(cuGraphicsMapResources(1, &res, stream));
CUdeviceptr p; size_t sz;
CU_CHECK(cuGraphicsResourceGetMappedPointer(&p, &sz, res));
// ... kernel ...
CU_CHECK(cuGraphicsUnmapResources(1, &res, stream));
CU_CHECK(cuGraphicsUnregisterResource(res));
```

| 模組 | 註冊函式 |
|------|----------|
| OpenGL | `cuGraphicsGLRegisterBuffer / RegisterImage` |
| Direct3D 9/10/11 | `cuGraphicsD3D{9,10,11}RegisterResource` |
| VDPAU | `cuVDPAUCtxCreate`、`cuGraphicsVDPAURegisterVideoSurface` |
| EGL | `cuGraphicsEGLRegisterImage`、`cuEGLStreamConsumerConnect`、`cuEGLStreamProducerPresentFrame` |

EGL 互通是 Jetson / 嵌入式 zero-copy 影像管線的重要一環，`CUeglFrame` 描述 EGLImage 對應的 CUDA array 或指標。

## Driver Entry Point Access（6.33）

直接以符號名稱取得函式位址，可指定版本、避免連結期綁定到舊版 ABI。

```cpp
void* pfn = nullptr;
CUdriverProcAddressQueryResult q;
CU_CHECK(cuGetProcAddress("cuMemAlloc", &pfn, /*cudaVersion=*/12000,
                          CU_GET_PROC_ADDRESS_DEFAULT, &q));
auto myMemAlloc = (CUresult (*)(CUdeviceptr*, size_t))pfn;
```

| 用途 | 說明 |
|------|------|
| 版本控制 | 傳 `cudaVersion` 取得該版本語意的函式（對應 `_v2` 等） |
| 動態載入 | 不連結 `libcuda`，用 `dlopen("libcuda.so.1")` 後取 `cuGetProcAddress` |
| 新 API 探測 | `q` 回傳 `SUCCESS / SYMBOL_NOT_FOUND / VERSION_NOT_SUFFICIENT`，舊 driver 上安全降級 |
| Per-thread stream | `CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM` |

版本混用規則見 [[CUDA-DriverAPI-01-ConceptsAndBehavior]] 第 5 節。

## Coredump Attributes Control（6.34）

控制 GPU 發生例外時的 core dump 行為（等同環境變數 `CUDA_ENABLE_COREDUMP_ON_EXCEPTION` 等，但可程式化設定）。

```cpp
bool on = true;
size_t sz = sizeof(on);
CU_CHECK(cuCoredumpSetAttributeGlobal(CU_COREDUMP_ENABLE_ON_EXCEPTION, &on, &sz));

char path[] = "/tmp/core_%h_%p.nvcudmp";    // %h=hostname, %p=pid
sz = sizeof(path);
CU_CHECK(cuCoredumpSetAttributeGlobal(CU_COREDUMP_FILE, path, &sz));
```

主要屬性：`ENABLE_ON_EXCEPTION`、`TRIGGER_HOST`、`LIGHTWEIGHT`、`ENABLE_USER_TRIGGER`、`FILE`、`PIPE`。產生的 `.nvcudmp` 以 `cuda-gdb` 載入分析。

## Profiler Control（6.37）

```cpp
CU_CHECK(cuProfilerStart());
// 只想分析的區段
CU_CHECK(cuProfilerStop());
```

6.36 的 `cuProfilerInitialize` 已 DEPRECATED。搭配 Nsight 的 `--profile-from-start off` 使用。

## 常用 Array / 繁雜型別速查

| 型別 | 說明 |
|------|------|
| `CUarray` | CUDA array（不透明，供 texture / surface） |
| `CUmipmappedArray` | Mipmap array |
| `CUtexObject` / `CUsurfObject` | 64-bit object handle |
| `CUexternalMemory` / `CUexternalSemaphore` | 外部資源 |
| `CUgraphicsResource` | 圖形 API 資源 |
| `CUtensorMap` | 128 bytes、64-byte 對齊的 TMA 描述子 |
