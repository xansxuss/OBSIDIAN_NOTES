---
title: CUDA NVRTC Ch05 - Basic Usage
source: https://docs.nvidia.com/cuda/archive/12.6.0/nvrtc/index.html#basic-usage
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-12
description: 以 SAXPY 示範 NVRTC 基本流程：建立 program、編譯、取 log 與 PTX、銷毀，再用 Driver API 載入執行
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - nvrtc
  - saxpy
  - driver-api
  - nvidia
---

# 第 5 章 Basic Usage

> 官方章節：5. Basic Usage（Figure 1–6）
> 索引：[[NVRTC/_index|NVRTC 索引]]
> 完整可編譯版本見 [[CUDA-NVRTC-Ch10-ExampleSAXPY]]（本章為了易讀省略錯誤檢查）。

## 流程圖

```
字串形式的 CUDA 原始碼
   │ nvrtcCreateProgram
   ▼
nvrtcProgram ──nvrtcCompileProgram(options)──► log ＋ PTX
   │                                              │
   │ nvrtcDestroyProgram                          │ cuModuleLoadDataEx
   ▼                                              ▼
 釋放資源                                 CUmodule → CUfunction → cuLaunchKernel
```

## Step 1：準備 CUDA 原始碼字串（Figure 1）

```cpp
const char *saxpy = "                                          \n\
extern \"C\" __global__                                        \n\
void saxpy(float a, float *x, float *y, float *out, size_t n)  \n\
{                                                              \n\
   size_t tid = blockIdx.x * blockDim.x + threadIdx.x;         \n\
   if (tid < n) {                                              \n\
      out[tid] = a * x[tid] + y[tid];                          \n\
   }                                                           \n\
}                                                              \n";
```
- `extern "C"` 讓函式名稱不被 C++ mangle，之後可直接用 `"saxpy"` 在 module 中查找（若不用 `extern "C"` 就要走 [[CUDA-NVRTC-Ch06-AccessingLoweredNames]]）。

## Step 2：建立 `nvrtcProgram`（Figure 2）

```cpp
nvrtcProgram prog;
nvrtcCreateProgram(&prog,      // 輸出 handle
        saxpy,                 // 原始碼字串
        "saxpy.cu",            // 程式名稱（用於診斷訊息）
        0,                     // numHeaders：SAXPY 沒有 #include
        NULL,                  // headers
        NULL);                 // includeNames
```
- 若原始碼有 `#include <foo.h>`、`#include <bar.h>`：`numHeaders = 2`，`headers = {"<foo.h 的內容>", "<bar.h 的內容>"}`，`includeNames = {"foo.h", "bar.h"}`。
- 或者：header 若保證在執行期存在於檔案系統，改用編譯選項 `-I`。

## Step 3：編譯（Figure 3）

```cpp
const char *opts[] = {"--gpu-architecture=compute_80",
                      "--fmad=false"};        // 關閉乘加合併
nvrtcCompileProgram(prog, 2, opts);
```
- 同一個 `nvrtcProgram` 可用不同選項**多次編譯**，但**只能取得最後一次編譯**的 PTX 與 log。

## Step 4：取得 log 與 PTX（Figure 4）

```cpp
size_t logSize;
nvrtcGetProgramLogSize(prog, &logSize);
char *log = new char[logSize];
nvrtcGetProgramLog(prog, log);

size_t ptxSize;
nvrtcGetPTXSize(prog, &ptxSize);
char *ptx = new char[ptxSize];
nvrtcGetPTX(prog, ptx);
```
- 編譯**失敗**時 NVRTC **不會產生有效 PTX**；編譯**成功**時仍可能有 log（警告等）。

## Step 5：銷毀（Figure 5）

```cpp
nvrtcDestroyProgram(&prog);
```

## Step 6：用 Driver API 執行（Figure 6）

```cpp
CUdevice cuDevice; CUcontext context; CUmodule module; CUfunction kernel;
cuInit(0);
cuDeviceGet(&cuDevice, 0);
cuCtxCreate(&context, 0, cuDevice);
cuModuleLoadDataEx(&module, ptx, 0, 0, 0);       // 載入 NVRTC 產生的 PTX（driver 此時 JIT 成 SASS）
cuModuleGetFunction(&kernel, module, "saxpy");   // 以 extern "C" 的原名查找

size_t n = NUM_THREADS * NUM_BLOCKS;
size_t bufferSize = n * sizeof(float);
// ... 準備 hX、hY、hOut，cuMemAlloc dX、dY、dOut，cuMemcpyHtoD ...
void *args[] = { &a, &dX, &dY, &dOut, &n };      // 每個元素是「指向參數的指標」
cuLaunchKernel(kernel,
               NUM_BLOCKS, 1, 1,                 // grid
               NUM_THREADS, 1, 1,                // block
               0, NULL,                          // shared mem、stream
               args, 0);
cuCtxSynchronize();
cuMemcpyDtoH(hOut, dOut, bufferSize);
```

> 註：官方 Figure 6 在這裡把 grid／block 的順序寫成 `NUM_THREADS ... NUM_BLOCKS`（先 threads 後 blocks），而完整範例（Ch10）與 `cuLaunchKernel` 簽名都是**先 grid 再 block**。上面採用 Ch10 的正確順序；對照原文時請留意。另官方 Figure 6 的 `size_t n = size_t n = ...` 是重複宣告的筆誤。

上一章：[[CUDA-NVRTC-Ch04-Language]]｜索引：[[NVRTC/_index|NVRTC 索引]]｜下一章：[[CUDA-NVRTC-Ch06-AccessingLoweredNames]]
