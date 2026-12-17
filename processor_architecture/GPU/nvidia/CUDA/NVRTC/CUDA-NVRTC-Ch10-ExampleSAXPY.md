---
title: CUDA NVRTC Ch10 - Example SAXPY
source: https://docs.nvidia.com/cuda/archive/12.6.0/nvrtc/index.html#example-saxpy
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-12
description: 完整可編譯的 NVRTC SAXPY 範例（saxpy.cpp）與 Linux／Windows 動態庫、靜態庫建置指令
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - nvrtc
  - example
  - saxpy
  - build
  - nvidia
---

# 第 10 章 Example: SAXPY

> 官方章節：10. Example: SAXPY（10.1 Code (saxpy.cpp)、10.2 Host Type Name Build Instructions）
> 索引：[[NVRTC/_index|NVRTC 索引]]
> 分步講解見 [[CUDA-NVRTC-Ch05-BasicUsage]]。

## 10.1 Code (saxpy.cpp)

以下依官方範例整理（加上功能分段註解）：

```cpp
#include <nvrtc.h>
#include <cuda.h>
#include <iostream>

#define NUM_THREADS 128
#define NUM_BLOCKS  32

// ── 錯誤檢查巨集：失敗就印出錯誤名稱並結束 ──
#define NVRTC_SAFE_CALL(x)                                          \
  do { nvrtcResult result = x;                                      \
       if (result != NVRTC_SUCCESS) {                               \
         std::cerr << "\nerror: " #x " failed with error "          \
                   << nvrtcGetErrorString(result) << '\n'; exit(1); \
       } } while(0)
#define CUDA_SAFE_CALL(x)                                           \
  do { CUresult result = x;                                         \
       if (result != CUDA_SUCCESS) {                                \
         const char *msg; cuGetErrorName(result, &msg);             \
         std::cerr << "\nerror: " #x " failed with error "          \
                   << msg << '\n'; exit(1);                         \
       } } while(0)

// ── 要在執行期編譯的 device 碼 ──
const char *saxpy = "                                          \n\
extern \"C\" __global__                                        \n\
void saxpy(float a, float *x, float *y, float *out, size_t n)  \n\
{                                                              \n\
  size_t tid = blockIdx.x * blockDim.x + threadIdx.x;          \n\
  if (tid < n) { out[tid] = a * x[tid] + y[tid]; }             \n\
}                                                              \n";

int main()
{
  // 1) 建立並編譯 program（關閉 FMAD；未指定 -arch → 預設 compute_52 的 PTX）
  nvrtcProgram prog;
  NVRTC_SAFE_CALL(nvrtcCreateProgram(&prog, saxpy, "saxpy.cu", 0, NULL, NULL));
  const char *opts[] = {"--fmad=false"};
  nvrtcResult compileResult = nvrtcCompileProgram(prog, 1, opts);

  // 2) 先印 log（即使成功也可能有警告），失敗則結束
  size_t logSize;
  NVRTC_SAFE_CALL(nvrtcGetProgramLogSize(prog, &logSize));
  char *log = new char[logSize];
  NVRTC_SAFE_CALL(nvrtcGetProgramLog(prog, log));
  std::cout << log << '\n';
  delete[] log;
  if (compileResult != NVRTC_SUCCESS) exit(1);

  // 3) 取得 PTX，之後即可銷毀 program
  size_t ptxSize;
  NVRTC_SAFE_CALL(nvrtcGetPTXSize(prog, &ptxSize));
  char *ptx = new char[ptxSize];
  NVRTC_SAFE_CALL(nvrtcGetPTX(prog, ptx));
  NVRTC_SAFE_CALL(nvrtcDestroyProgram(&prog));

  // 4) Driver API：初始化、建 context、載入 PTX、取得 kernel
  CUdevice cuDevice; CUcontext context; CUmodule module; CUfunction kernel;
  CUDA_SAFE_CALL(cuInit(0));
  CUDA_SAFE_CALL(cuDeviceGet(&cuDevice, 0));
  CUDA_SAFE_CALL(cuCtxCreate(&context, 0, cuDevice));
  CUDA_SAFE_CALL(cuModuleLoadDataEx(&module, ptx, 0, 0, 0));
  CUDA_SAFE_CALL(cuModuleGetFunction(&kernel, module, "saxpy"));

  // 5) 準備資料與 device 緩衝
  size_t n = NUM_THREADS * NUM_BLOCKS;
  size_t bufferSize = n * sizeof(float);
  float a = 5.1f;
  float *hX = new float[n], *hY = new float[n], *hOut = new float[n];
  for (size_t i = 0; i < n; ++i) { hX[i] = (float)i; hY[i] = (float)(i * 2); }
  CUdeviceptr dX, dY, dOut;
  CUDA_SAFE_CALL(cuMemAlloc(&dX, bufferSize));
  CUDA_SAFE_CALL(cuMemAlloc(&dY, bufferSize));
  CUDA_SAFE_CALL(cuMemAlloc(&dOut, bufferSize));
  CUDA_SAFE_CALL(cuMemcpyHtoD(dX, hX, bufferSize));
  CUDA_SAFE_CALL(cuMemcpyHtoD(dY, hY, bufferSize));

  // 6) 啟動 kernel（注意：先 grid 再 block）
  void *args[] = { &a, &dX, &dY, &dOut, &n };
  CUDA_SAFE_CALL(cuLaunchKernel(kernel,
                                NUM_BLOCKS, 1, 1,     // grid dim
                                NUM_THREADS, 1, 1,    // block dim
                                0, NULL,              // shared mem, stream
                                args, 0));
  CUDA_SAFE_CALL(cuCtxSynchronize());

  // 7) 取回結果並列印
  CUDA_SAFE_CALL(cuMemcpyDtoH(hOut, dOut, bufferSize));
  for (size_t i = 0; i < n; ++i)
    std::cout << a << " * " << hX[i] << " + " << hY[i] << " = " << hOut[i] << '\n';

  // 8) 釋放資源
  CUDA_SAFE_CALL(cuMemFree(dX));  CUDA_SAFE_CALL(cuMemFree(dY));  CUDA_SAFE_CALL(cuMemFree(dOut));
  CUDA_SAFE_CALL(cuModuleUnload(module));
  CUDA_SAFE_CALL(cuCtxDestroy(context));
  delete[] hX; delete[] hY; delete[] hOut; delete[] ptx;
  return 0;
}
```

### 程式分類與功能
| 區段 | 功能 |
|------|------|
| 巨集 `NVRTC_SAFE_CALL`／`CUDA_SAFE_CALL` | 統一錯誤處理（NVRTC 用 `nvrtcGetErrorString`，Driver API 用 `cuGetErrorName`）|
| `saxpy` 字串 | 要被 NVRTC 編譯的 device 碼；`extern "C"` 避免 mangling |
| 步驟 1–3 | NVRTC：建立、編譯、取 log、取 PTX、銷毀 |
| 步驟 4 | Driver API：`cuModuleLoadDataEx` 讓 driver 把 PTX JIT 成目前 GPU 的 SASS |
| 步驟 5–7 | 資料準備、啟動與取回 |
| 步驟 8 | 釋放資源 |

## 10.2 Build Instructions
> 官方章節標題為 "Host Type Name Build Instructions"（與 Ch12 同名，疑為文件複製貼上的筆誤；內容是本 SAXPY 範例的建置方式）。

假設環境變數 `CUDA_PATH` 指向 CUDA Toolkit 安裝目錄。

| 連結方式 | Linux |
|----------|-------|
| NVRTC 共享庫 | `g++ saxpy.cpp -o saxpy -I $CUDA_PATH/include -L $CUDA_PATH/lib64 -lnvrtc -lcuda -Wl,-rpath,$CUDA_PATH/lib64` |
| NVRTC 靜態庫 | `g++ saxpy.cpp -o saxpy -I $CUDA_PATH/include -L $CUDA_PATH/lib64 -lnvrtc_static -lnvrtc-builtins_static -lnvptxcompiler_static -lcuda -lpthread` |

```bat
:: Windows — 共享庫
cl.exe saxpy.cpp /Fesaxpy ^
   /I "%CUDA_PATH%"\include ^
   "%CUDA_PATH%"\lib\x64\nvrtc.lib "%CUDA_PATH%"\lib\x64\cuda.lib

:: Windows — 靜態庫
cl.exe saxpy.cpp /Fesaxpy ^
   /I "%CUDA_PATH%"\include ^
   "%CUDA_PATH%"\lib\x64\nvrtc_static.lib ^
   "%CUDA_PATH%"\lib\x64\nvrtc-builtins_static.lib ^
   "%CUDA_PATH%"\lib\x64\nvptxcompiler_static.lib ^
   "%CUDA_PATH%"\lib\x64\cuda.lib user32.lib Ws2_32.lib
```

- 注意要連 `-lcuda`（Driver API），而不是 `-lcudart`：這個範例全程使用 Driver API。

上一章：[[CUDA-NVRTC-Ch09-MiscellaneousNotes]]｜索引：[[NVRTC/_index|NVRTC 索引]]｜下一章：[[CUDA-NVRTC-Ch11-ExampleLoweredName]]
