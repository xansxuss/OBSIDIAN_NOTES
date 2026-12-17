---
title: CUDA Programming Guide 07 - C++ Language Extensions
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/index.html
author:
published:
created: 2026-11-07
description: CUDA C++ 語言擴充：執行空間修飾詞、記憶體修飾詞、內建變數、Warp 函式、Atomic、非同步拷貝
categorization: processor_architecture/GPU/nvidia
tags:
  - CUDA
  - CUDACpp
  - WarpIntrinsics
  - Atomic
  - AsyncCopy
  - CUDAKernel
---

## 7.1 函式執行空間修飾詞

| 修飾詞 | 執行於 | 呼叫自 | 說明 |
|--------|--------|--------|------|
| `__global__` | Device | Host（或 Device，CDP） | Kernel 函式，非同步啟動，回傳 `void` |
| `__device__` | Device | Device | 一般 device 函式 |
| `__host__` | Host | Host | 一般 host 函式（預設） |
| `__host__ __device__` | 兩者 | 兩者 | 同時編譯兩份 |
| `__noinline__` | Device | Device | 強制不 inline |
| `__forceinline__` | Device | Device | 強制 inline |

---

## 7.2 變數記憶體空間修飾詞

| 修飾詞 | 位置 | 範圍 | 生命週期 |
|--------|------|------|---------|
| `__device__` | Global memory | 所有 thread | 程式全程 |
| `__constant__` | Constant memory（64KB） | 所有 thread（唯讀） | 程式全程 |
| `__shared__` | Shared memory | Block 內 thread | Block 存活期 |
| `__managed__` | Unified Memory | Host + Device | 程式全程 |
| `__restrict__` | （指標修飾，非記憶體空間） | — | — |

```cpp
__device__ float d_array[1024];       // global memory
__constant__ float c_coeff[256];      // constant memory（host 端寫入）
__shared__ float s_tile[32][32];      // shared memory（block 內共用）
__managed__ int m_counter;            // unified memory
```

相關筆記：[[Unified_Memory_by_cuda]] · [[cuda_struct]]

---

## 7.3 內建向量型別

```cpp
// 整數向量（1~4 分量）
int2, int3, int4
uint2, uint3, uint4
short2, short4
char4, uchar4  ← 常用於影像 RGBA

// 浮點向量
float2, float3, float4
double2

// 建構
float4 v = make_float4(1.0f, 2.0f, 3.0f, 4.0f);
v.x; v.y; v.z; v.w;  // 分量存取
```

相關筆記：[[cuda_make_uchar3]]

---

## 7.4 內建變數

```cpp
// Thread 座標
threadIdx.x / .y / .z   // thread 在 block 內的索引
blockIdx.x  / .y / .z   // block 在 grid 內的索引
blockDim.x  / .y / .z   // block 的尺寸
gridDim.x   / .y / .z   // grid 的尺寸
warpSize                 // = 32（目前所有架構）
```

常用計算全域索引：

```cpp
int gid = blockIdx.x * blockDim.x + threadIdx.x;
```

相關筆記：[[block_grid]] · [[dim3_setting]] · [[cuda_kernel_function_Execution_Configuration]]

---

## 7.5 Memory Fence 函式

控制記憶體操作的可見性順序：

```cpp
__threadfence_block();   // block 內 thread 可見
__threadfence();         // device 內所有 thread 可見
__threadfence_system();  // host + device（Unified Memory）可見
```

> 與 `__syncthreads()` 不同：fence 不帶同步點，只保證順序

---

## 7.6 同步函式

```cpp
__syncthreads();          // block 內 barrier（所有 thread 到達才繼續）
__syncwarp(mask);         // warp 內 barrier（mask 指定參與的 lane）
__syncthreads_count(pred);  // 回傳 pred 為 true 的 thread 數
__syncthreads_and(pred);    // 所有 thread 的 pred AND
__syncthreads_or(pred);     // 所有 thread 的 pred OR
```

---

## 7.7 Warp 內建函式

### 7.7.1 Vote 函式

```cpp
// 回傳 warp 內 predicate 的位元遮罩（32-bit）
unsigned __ballot_sync(unsigned mask, int predicate);

// 所有 active thread 的 predicate 皆為 true？
int __all_sync(unsigned mask, int predicate);

// 任一 active thread 的 predicate 為 true？
int __any_sync(unsigned mask, int predicate);
```

### 7.7.2 Shuffle 函式（資料在 warp 內交換，無需 shared memory）

```cpp
// 廣播：lane srcLane 的值廣播給所有 lane
T __shfl_sync(unsigned mask, T var, int srcLane, int width=32);

// 向上/向下偏移
T __shfl_up_sync(unsigned mask, T var, unsigned delta, int width=32);
T __shfl_down_sync(unsigned mask, T var, unsigned delta, int width=32);

// XOR 交換（蝶形網路用）
T __shfl_xor_sync(unsigned mask, T var, int laneMask, int width=32);
```

**應用範例 - Warp Reduction**：

```cpp
// 在 warp 內做加法 reduce（不需 shared memory）
float warpReduceSum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1)
        val += __shfl_down_sync(0xffffffff, val, offset);
    return val;  // lane 0 持有總和
}
```

### 7.7.3 Match 函式（CC 7.0+）

```cpp
// 回傳 warp 內與自己的 var 值相同的 lane 遮罩
unsigned __match_any_sync(unsigned mask, T value);
unsigned __match_all_sync(unsigned mask, T value, int* pred);
```

### 7.7.4 Reduce 函式（CC 8.0+）

```cpp
// warp 內 reduce，直接回傳結果（比 Shuffle 實作更高效）
int __reduce_add_sync(unsigned mask, unsigned value);
int __reduce_min_sync(unsigned mask, unsigned value);
int __reduce_max_sync(unsigned mask, unsigned value);
unsigned __reduce_and_sync(unsigned mask, unsigned value);
unsigned __reduce_or_sync(unsigned mask, unsigned value);
unsigned __reduce_xor_sync(unsigned mask, unsigned value);
```

---

## 7.8 Atomic 函式

相關筆記：[[CUDA_C++_atomic]]

```cpp
// Global / Shared memory 皆可
int atomicAdd(int* addr, int val);
int atomicSub(int* addr, int val);
int atomicExch(int* addr, int val);     // 交換並回傳舊值
int atomicMin(int* addr, int val);
int atomicMax(int* addr, int val);
unsigned atomicAnd(unsigned* addr, unsigned val);
unsigned atomicOr(unsigned* addr, unsigned val);
unsigned atomicXor(unsigned* addr, unsigned val);
int atomicCAS(int* addr, int compare, int val);  // Compare-And-Swap

// float atomicAdd：CC 2.0+ 支援 float，CC 7.0+ 支援 double
float atomicAdd(float* addr, float val);
double atomicAdd(double* addr, double val);
```

---

## 7.9 非同步記憶體拷貝（Async Copy）

從 Ampere（CC 8.0）起：

### memcpy_async（Global → Shared）

```cpp
#include <cuda/barrier>
#include <cooperative_groups/memcpy_async.h>

namespace cg = cooperative_groups;
auto block = cg::this_thread_block();

// 非同步從 global 拷貝到 shared
__shared__ float smem[N];
cg::memcpy_async(block, smem, gmem, sizeof(float) * N);
cg::wait(block);  // 等待完成
```

### cuda::pipeline

```cpp
#include <cuda/pipeline>

__shared__ alignas(16) float smemA[2][N];  // double buffer
cuda::pipeline<cuda::thread_scope_thread> pipe = cuda::make_pipeline();

for (int i = 0; i < steps; i++) {
    pipe.producer_acquire();
    cuda::memcpy_async(smemA[i%2], &gmem[i*N], sizeof(float)*N, pipe);
    pipe.producer_commit();
    pipe.consumer_wait();
    // 使用 smemA[i%2]...
    pipe.consumer_release();
}
```

### TMA（Tensor Memory Accelerator，CC 9.0+）

Hopper 新增硬體 DMA 引擎，直接在 Tensor Map 描述的多維空間中拷貝，不需 thread 參與：

```cpp
// 由 host 建立 Tensor Map descriptor
CUtensorMap tensorMap;
cuTensorMapEncodeTiled(&tensorMap, ...);

// 在 kernel 中由單一 thread 發起（其他 thread 不參與）
__cluster_dims__(2, 1, 1)
__global__ void kernel(const CUtensorMap* map) {
    __shared__ alignas(128) float smem[128];
    if (threadIdx.x == 0)
        cp.async.bulk.tensor ...  // PTX 層級
    __syncthreads();
}
```

---

## 7.10 Execution Configuration（啟動配置）

```cpp
kernel<<<gridDim, blockDim, sharedMemBytes, stream>>>(args...);

// gridDim / blockDim 可用 int 或 dim3
dim3 grid(16, 16, 1);
dim3 block(16, 16, 1);
kernel<<<grid, block, 0, nullptr>>>(d_data);
```

---

## 7.11 Dynamic Parallelism（Device Launch）

在 device 上啟動 kernel（見 [[CUDA-Programming-Guide-09-DynamicParallelism]]）：

```cpp
__global__ void parent_kernel() {
    child_kernel<<<grid, block>>>(args);
    cudaDeviceSynchronize();  // 等待子 kernel 完成
}
```
