---
title: CUDA Runtime API - External Resource Interop、Texture/Surface、Version
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-runtime-api/group__CUDART__EXTRES.html
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-07
description: Vulkan/DX12/Metal 外部記憶體匯入、Texture/Surface Object API、cudaDriverGetVersion 版本查詢
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - runtime-api
  - interop
  - texture
  - surface
  - vulkan
  - opengl
  - nvidia
---

# External Resource Interop & Texture/Surface (6.7, 6.27-6.28)

## External Resource Interoperability（6.7）

允許 CUDA 匯入 Vulkan / DirectX 12 / OpenGL / Metal 分配的記憶體與同步原語，  
實現零拷貝 GPU 資源共用（Render + Compute 混合管線）。

### 匯入外部記憶體（External Memory）

```cpp
// 以 Vulkan VkDeviceMemory 為例
cudaExternalMemoryHandleDesc extMemDesc = {};
extMemDesc.type = cudaExternalMemoryHandleTypeOpaqueFd;  // Linux
// extMemDesc.type = cudaExternalMemoryHandleTypeOpaqueWin32;  // Windows
extMemDesc.handle.fd = vulkanMemoryFd;   // 從 Vulkan 取得的 file descriptor
extMemDesc.size = bufferSize;
extMemDesc.flags = 0;  // cudaExternalMemoryDedicated（專用分配）

cudaExternalMemory_t extMem;
cudaImportExternalMemory(&extMem, &extMemDesc);

// 將外部記憶體映射為 CUDA device pointer
cudaExternalMemoryBufferDesc bufDesc = {};
bufDesc.offset = 0;
bufDesc.size = bufferSize;
bufDesc.flags = 0;

void* devPtr;
cudaExternalMemoryGetMappedBuffer(&devPtr, extMem, &bufDesc);

// 現在 devPtr 可在 CUDA kernel 中使用
myKernel<<<grid, block>>>(devPtr, n);

// 清理
cudaDestroyExternalMemory(extMem);
```

### 匯入 Mipmap Array（Texture 用）

```cpp
cudaExternalMemoryMipmappedArrayDesc mipmapDesc = {};
mipmapDesc.offset = 0;
mipmapDesc.formatDesc = cudaCreateChannelDesc<float4>();
mipmapDesc.extent = make_cudaExtent(width, height, 0);
mipmapDesc.flags = 0;
mipmapDesc.numLevels = mipLevels;

cudaMipmappedArray_t mipmappedArray;
cudaExternalMemoryGetMappedMipmappedArray(&mipmappedArray, extMem, &mipmapDesc);
```

---

### 匯入外部同步原語（Semaphore）

```cpp
cudaExternalSemaphoreHandleDesc semDesc = {};
semDesc.type = cudaExternalSemaphoreHandleTypeOpaqueFd;
semDesc.handle.fd = vulkanSemaphoreFd;

cudaExternalSemaphore_t extSem;
cudaImportExternalSemaphore(&extSem, &semDesc);

// 等待 Vulkan 信號（GPU 端等待，不阻塞 CPU）
cudaExternalSemaphoreWaitParams waitParams = {};
waitParams.params.fence.value = 0;
waitParams.flags = 0;
cudaWaitExternalSemaphoresAsync(&extSem, &waitParams, 1, stream);

// CUDA 工作...
myKernel<<<grid, block, 0, stream>>>(devPtr, n);

// 通知 Vulkan（signal semaphore）
cudaExternalSemaphoreSignalParams sigParams = {};
sigParams.params.fence.value = 0;
sigParams.flags = 0;
cudaSignalExternalSemaphoresAsync(&extSem, &sigParams, 1, stream);

cudaDestroyExternalSemaphore(extSem);
```

### handle type 對照表

| `cudaExternalMemoryHandleType` | 平台 |
|-------------------------------|------|
| `cudaExternalMemoryHandleTypeOpaqueFd` | Linux（POSIX fd） |
| `cudaExternalMemoryHandleTypeOpaqueWin32` | Windows（HANDLE） |
| `cudaExternalMemoryHandleTypeD3D12Heap` | DirectX 12 |
| `cudaExternalMemoryHandleTypeD3D11Resource` | DirectX 11 |
| `cudaExternalMemoryHandleTypeVulkanBuffer` | Vulkan（buffer） |
| `cudaExternalMemoryHandleTypeNvSciBuf` | NvSci（嵌入式） |

---

## Texture Object API（6.27）

Texture Object 是 CUDA 5.0+ 的 **per-kernel binding** 方式（取代已廢棄的全域 texture reference）。

### 建立 Texture Object

```cpp
// 1. 分配 CUDA Array（供 Texture 讀取）
cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc<float>();
cudaArray_t cuArray;
cudaMallocArray(&cuArray, &channelDesc, width, height);

// 2. 上傳資料
cudaMemcpy2DToArray(cuArray, 0, 0,
    h_data, width * sizeof(float),
    width * sizeof(float), height,
    cudaMemcpyHostToDevice);

// 3. 設定 Resource Descriptor（綁定 Array）
struct cudaResourceDesc resDesc = {};
resDesc.resType = cudaResourceTypeArray;
resDesc.res.array.array = cuArray;

// 4. 設定 Texture Descriptor（採樣參數）
struct cudaTextureDesc texDesc = {};
texDesc.addressMode[0] = cudaAddressModeClamp;   // U 軸邊界模式
texDesc.addressMode[1] = cudaAddressModeClamp;   // V 軸邊界模式
texDesc.filterMode = cudaFilterModeLinear;        // 雙線性插值
texDesc.readMode = cudaReadModeElementType;       // 直接讀 float
texDesc.normalizedCoords = 1;                     // 使用 [0,1] 正規化座標

// 5. 建立 Texture Object
cudaTextureObject_t texObj = 0;
cudaCreateTextureObject(&texObj, &resDesc, &texDesc, nullptr);
```

### Kernel 中使用

```cpp
__global__ void textureKernel(cudaTextureObject_t tex,
                               float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    // 正規化座標取樣（雙線性插值）
    float u = (x + 0.5f) / width;
    float v = (y + 0.5f) / height;
    output[y * width + x] = tex2D<float>(texObj, u, v);
}
```

### 資源類型

| `cudaResourceType` | 說明 |
|--------------------|------|
| `cudaResourceTypeArray` | CUDA Array（2D/3D + Mipmap） |
| `cudaResourceTypeMipmappedArray` | Mipmap 多層 Array |
| `cudaResourceTypeLinear` | 線性記憶體（不支援 Mipmap/Filter） |
| `cudaResourceTypePitch2D` | Pitched 2D 記憶體 |

### 清理

```cpp
cudaDestroyTextureObject(texObj);
cudaFreeArray(cuArray);
```

---

## Surface Object API（6.28）

Surface 允許 **GPU 端寫入** CUDA Array（Texture 只能讀取）。  
常用於影像後處理（compute→texture→display）。

```cpp
// 建立 Surface（需要 cudaArraySurfaceLoadStore flag）
cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc<uchar4>();
cudaArray_t cuArray;
cudaMallocArray(&cuArray, &channelDesc, width, height,
    cudaArraySurfaceLoadStore);  // ← 必須加此 flag

struct cudaResourceDesc resDesc = {};
resDesc.resType = cudaResourceTypeArray;
resDesc.res.array.array = cuArray;

cudaSurfaceObject_t surfObj = 0;
cudaCreateSurfaceObject(&surfObj, &resDesc);
```

```cpp
// Kernel 中寫入 Surface
__global__ void writeSurface(cudaSurfaceObject_t surf,
                              int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    uchar4 pixel = make_uchar4(x % 255, y % 255, 128, 255);
    surf2Dwrite(pixel, surf, x * sizeof(uchar4), y);
}
```

```cpp
cudaDestroySurfaceObject(surfObj);
cudaFreeArray(cuArray);
```

---

## Mipmap 操作

```cpp
cudaMipmappedArray_t mipmapArr;
cudaMallocMipmappedArray(&mipmapArr, &channelDesc,
    make_cudaExtent(width, height, 0),
    mipLevels);  // mip level 數

// 取得特定 level 的 array
cudaArray_t level0;
cudaGetMipmappedArrayLevel(&level0, mipmapArr, 0);  // level 0 = 最大解析度
```

---

## Version Management (6.29) & Profiler Control (6.34)

```cpp
// 版本查詢（格式：Major*1000 + Minor*10）
int runtimeVer, driverVer;
cudaRuntimeGetVersion(&runtimeVer);  // e.g. 12060
cudaDriverGetVersion(&driverVer);

// 動態控制 profiler 範圍（Nsight / nvprof）
cudaProfilerStart();
// ... 要 profile 的熱點 ...
cudaProfilerStop();
```

---

## OpenGL Interop（Legacy）

```cpp
// 傳統 OpenGL 互操作（cudaGL.h）
cudaGraphicsResource_t resource;
cudaGraphicsGLRegisterBuffer(&resource, glBufferID,
    cudaGraphicsMapFlagsWriteDiscard);

cudaGraphicsMapResources(1, &resource, stream);
void* devPtr; size_t size;
cudaGraphicsResourceGetMappedPointer(&devPtr, &size, resource);

myKernel<<<grid, block, 0, stream>>>((float*)devPtr, n);

cudaGraphicsUnmapResources(1, &resource, stream);
cudaGraphicsUnregisterResource(resource);
```

> 新專案建議使用 External Resource Interop（Vulkan/DX12）取代 OpenGL Interop
