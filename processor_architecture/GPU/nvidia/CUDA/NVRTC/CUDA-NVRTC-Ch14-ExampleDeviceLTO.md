---
title: CUDA NVRTC Ch14 - Example Device LTO (link time optimization)
source: https://docs.nvidia.com/cuda/archive/12.6.0/nvrtc/index.html#example-device-lto-link-time-optimization
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-12
description: 離線 nvcc 產生的 LTO IR（lto_XX fatbin）與 NVRTC -dlto 線上產生的 LTO IR，用 nvJitLink 連結最佳化後執行；含法律聲明
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - nvrtc
  - nvjitlink
  - lto
  - example
  - nvidia
---

# 第 14 章 Example: Device LTO (link time optimization)

> 官方章節：14. Example: Device LTO（14.1 Code (offline.cu)、14.2 Code (online.cpp)、14.3 Device LTO Build Instructions、14.4 Notices）
> 索引：[[NVRTC/_index|NVRTC 索引]]
> 相關：[[CUDA-NVCC-Ch06-SeparateCompilation]] §6.5（nvcc 的 `-dlto`）、[[CUDA-NVRTC-Ch04-Language]] §4.2

## 概念
兩份 LTO IR 一起最佳化：

| 單元 | 產生方式 |
|------|----------|
| **離線**（offline）| `nvcc -arch lto_XX -rdc=true -fatbin`，LTO IR 包在 fatbinary 中 |
| **線上**（online）| NVRTC 指定 `-dlto`（再取 `nvrtcGetLTOIR`）|

之後兩者交給 **nvJitLink**（`libnvJitLink`）：**連結 LTO IR → 對連結後的 IR 最佳化 → 產生 cubin**，再載入 GPU 執行。

## 14.1 Code (offline.cu)

```cpp
// 離線編譯的 device 函式，會被線上編譯的 kernel 呼叫
__device__ float compute(float a, float x, float y) {
    return a * x + y;
}
```

## 14.2 Code (online.cpp) — 程式邏輯

| 階段 | 做的事 |
|------|--------|
| ① GPU 碼 | `lto_saxpy` 字串：`extern __device__ float compute(...)`（只宣告，定義在 offline.cu）＋ `extern "C" __global__ saxpy`，內部呼叫 `compute(a, x[tid], y[tid])` |
| ② NVRTC 編譯 | 選項 `-dlto`、`--relocatable-device-code=true`；用 `nvrtcGetLTOIRSize`／`nvrtcGetLTOIR` 取 LTO IR（`-dlto` 不會產生 PTX／cubin）|
| ③ 決定架構 | 以 `cuDeviceGetAttribute` 取 compute capability 主／次版本，組成 `-arch=sm_<major*10+minor>` |
| ④ nvJitLink | `nvJitLinkCreate(&handle, 2, {"-dlto", "-arch=sm_XX"})` → `nvJitLinkAddFile(..., NVJITLINK_INPUT_FATBIN, "offline.fatbin")` → `nvJitLinkAddData(..., NVJITLINK_INPUT_LTOIR, LTOIR, LTOIRSize, "lto_online")` → `nvJitLinkComplete` |
| ⑤ 取 cubin | `nvJitLinkGetLinkedCubinSize`／`nvJitLinkGetLinkedCubin` → `nvJitLinkDestroy` |
| ⑥ 載入執行 | `cuModuleLoadData(&module, cubin)` → `cuModuleGetFunction(..., "saxpy")` → 啟動（同 SAXPY：32 blocks × 128 threads、a=5.1f）|
| ⑦ 清理 | `cuMemFree`、`cuModuleUnload`、`cuCtxDestroy`、`free(cubin)`、`delete[]` |

核心片段：

```cpp
// ② 線上編譯：產生 LTO IR
const char *opts[] = {"-dlto", "--relocatable-device-code=true"};
nvrtcCompileProgram(prog, 2, opts);
size_t LTOIRSize;
nvrtcGetLTOIRSize(prog, &LTOIRSize);
char *LTOIR = new char[LTOIRSize];
nvrtcGetLTOIR(prog, LTOIR);

// ③ 動態決定 link 的目標架構
int major = 0, minor = 0;
cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, cuDevice);
cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, cuDevice);
char smbuf[16];
sprintf(smbuf, "-arch=sm_%d", major * 10 + minor);
const char *lopts[] = {"-dlto", smbuf};

// ④ 連結兩份 LTO IR → 最佳化 → cubin
nvJitLinkHandle handle;
nvJitLinkCreate(&handle, 2, lopts);
nvJitLinkAddFile(handle, NVJITLINK_INPUT_FATBIN, "offline.fatbin");           // 需在目前目錄
nvJitLinkAddData(handle, NVJITLINK_INPUT_LTOIR, (void *)LTOIR, LTOIRSize, "lto_online");
nvJitLinkComplete(handle);                                                    // 實際連結＋最佳化
size_t cubinSize;
nvJitLinkGetLinkedCubinSize(handle, &cubinSize);
void *cubin = malloc(cubinSize);
nvJitLinkGetLinkedCubin(handle, cubin);
nvJitLinkDestroy(&handle);
```

> 官方的 `NVJITLINK_SAFE_CALL` 巨集在失敗時會用 `nvJitLinkGetErrorLogSize`／`nvJitLinkGetErrorLog` 把連結錯誤 log 印出，可直接沿用。

## 14.3 Device LTO Build Instructions

```bash
# 1) 離線：產生含 LTO IR 的 fatbin（lto_52 依目標改成對應的 lto_XX）
nvcc -arch lto_52 -rdc=true -fatbin offline.cu

# 2) 線上程式 — Linux 共享庫
g++ online.cpp -o online \
    -I $CUDA_PATH/include -L $CUDA_PATH/lib64 \
    -lnvrtc -lnvJitLink -lcuda -Wl,-rpath,$CUDA_PATH/lib64

# 2') 線上程式 — Linux 靜態庫
g++ online.cpp -o online \
    -I $CUDA_PATH/include -L $CUDA_PATH/lib64 \
    -lnvrtc_static -lnvrtc-builtins_static -lnvJitLink_static -lnvptxcompiler_static -lcuda \
    -lpthread
```

```bat
:: Windows — 共享庫
cl.exe online.cpp /Feonline ^
   /I "%CUDA_PATH%\include" ^
   "%CUDA_PATH%"\lib\x64\nvrtc.lib ^
   "%CUDA_PATH%"\lib\x64\nvJitLink.lib ^
   "%CUDA_PATH%"\lib\x64\cuda.lib

:: Windows — 靜態庫
cl.exe online.cpp /Feonline ^
   /I "%CUDA_PATH%"\include ^
   "%CUDA_PATH%"\lib\x64\nvrtc_static.lib ^
   "%CUDA_PATH%"\lib\x64\nvrtc-builtins_static.lib ^
   "%CUDA_PATH%"\lib\x64\nvJitLink_static.lib ^
   "%CUDA_PATH%"\lib\x64\nvptxcompiler_static.lib ^
   "%CUDA_PATH%"\lib\x64\cuda.lib user32.lib Ws2_32.lib
```

- 執行 `./online` 前，`offline.fatbin` 必須在**目前工作目錄**。
- 注意 `-arch lto_52` 與執行期 `-arch=sm_XX` 要對得上，LTO IR 才能被目標架構連結（LTOIR 僅保證同一主版本內相容，見 [[CUDA-NVCC-Ch06-SeparateCompilation]] §6.6.1）。

## 14.4 Notices
法律聲明（14.4.1 Notice、14.4.2 OpenCL、14.4.3 Trademarks），無技術內容：

- 14.4.1：文件僅供參考、不構成保證；產品不適用於醫療／軍事／航空／太空／維生設備；未授予任何智慧財產權授權；複製需事先書面同意；文件依現狀提供並限制賠償責任。
- 14.4.2：OpenCL 為 Apple Inc. 商標，經 Khronos Group 授權使用。
- 14.4.3：NVIDIA 與其標誌為 NVIDIA Corporation 的商標或註冊商標。

> 以上為概要性意譯；法律效力以官方原文為準。

上一章：[[CUDA-NVRTC-Ch13-ExampleDynamicParallelism]]｜索引：[[NVRTC/_index|NVRTC 索引]]｜下一章：—
