---
title: CUDA NVRTC Ch11 - Example Using Lowered Name
source: https://docs.nvidia.com/cuda/archive/12.6.0/nvrtc/index.html#example-using-lowered-name
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-12
description: lowered-name.cpp：同時查找 __global__ 函式、模板實例化與 __device__／__constant__ 變數的 mangled 名稱並驗證結果
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - nvrtc
  - example
  - lowered-name
  - nvidia
---

# 第 11 章 Example: Using Lowered Name

> 官方章節：11. Example: Using Lowered Name（11.1 Code (lowered-name.cpp)、11.2 Lowered Name Build Instructions）
> 索引：[[NVRTC/_index|NVRTC 索引]]
> 概念見 [[CUDA-NVRTC-Ch06-AccessingLoweredNames]]。

## 11.1 Code (lowered-name.cpp) — 程式邏輯

官方範例結構（錯誤檢查巨集同 [[CUDA-NVRTC-Ch10-ExampleSAXPY]]，不重複）：

| 階段 | 做的事 |
|------|--------|
| ① GPU 碼 | 定義 `__device__ int V1`、`static __global__ f1`、`namespace N1::N2` 內的 `__constant__ int V2` 與 `__global__ f2`、模板 `f3<T>`（結果 = `sizeof(T)`）|
| ② 註冊 | `kernel_name_vec`：`"&f1"`、`"N1::N2::f2"`、`"f3<int>"`、`"f3<double>"`；`variable_name_vec`：`"&V1"`、`"&N1::N2::V2"`；全部 `nvrtcAddNameExpression` |
| ③ 編譯 | `nvrtcCompileProgram(prog, 0, NULL)`（不給選項），取 log，取 PTX |
| ④ 載入 | `cuInit → cuDeviceGet → cuCtxCreate → cuModuleLoadDataEx` |
| ⑤ 設變數 | 對每個變數：`nvrtcGetLoweredName` → `cuModuleGetGlobal` → `cuMemcpyHtoD` 寫入初值（V1=100、V2=200）|
| ⑥ 跑 kernel | 對每個 kernel：`nvrtcGetLoweredName` → `cuModuleGetFunction` → `cuLaunchKernel`（1 block × 1 thread）→ 取回結果 |
| ⑦ 驗證 | 預期值：`f1`=10+100、`f2`=20+200、`f3<int>`=`sizeof(int)`、`f3<double>`=`sizeof(double)` |

核心迴圈（節錄）：

```cpp
// 設定 __device__/__constant__ 變數的初值
for (size_t i = 0; i < variable_name_vec.size(); ++i) {
    const char *name;
    NVRTC_SAFE_CALL(nvrtcGetLoweredName(prog, variable_name_vec[i].c_str(), &name));
    CUdeviceptr variable_addr;
    CUDA_SAFE_CALL(cuModuleGetGlobal(&variable_addr, NULL, module, name));
    CUDA_SAFE_CALL(cuMemcpyHtoD(variable_addr, &variable_initial_value[i], sizeof(int)));
}
// 啟動每個 kernel 並驗證
for (size_t i = 0; i < kernel_name_vec.size(); ++i) {
    const char *name;
    NVRTC_SAFE_CALL(nvrtcGetLoweredName(prog, kernel_name_vec[i].c_str(), &name));
    CUfunction kernel;
    CUDA_SAFE_CALL(cuModuleGetFunction(&kernel, module, name));
    void *args[] = { &dResult };
    CUDA_SAFE_CALL(cuLaunchKernel(kernel, 1,1,1, 1,1,1, 0, NULL, args, 0));
    CUDA_SAFE_CALL(cuCtxSynchronize());
    CUDA_SAFE_CALL(cuMemcpyDtoH(&hResult, dResult, sizeof(hResult)));
    if (expected_result[i] != hResult) { /* 印錯誤並 exit(1) */ }
}
```

> 重點：`nvrtcGetLoweredName` 必須在**編譯之後、`nvrtcDestroyProgram` 之前**呼叫；該範例把 `nvrtcDestroyProgram` 放在最後釋放資源時才做，正是為了這個原因。

## 11.2 Build Instructions

```bash
# Linux — 共享庫
g++ lowered-name.cpp -o lowered-name \
    -I $CUDA_PATH/include -L $CUDA_PATH/lib64 \
    -lnvrtc -lcuda -Wl,-rpath,$CUDA_PATH/lib64

# Linux — 靜態庫
g++ lowered-name.cpp -o lowered-name \
    -I $CUDA_PATH/include -L $CUDA_PATH/lib64 \
    -lnvrtc_static -lnvrtc-builtins_static -lnvptxcompiler_static \
    -lcuda -lpthread
```

```bat
:: Windows — 共享庫
cl.exe lowered-name.cpp /Felowered-name ^
  /I "%CUDA_PATH%"\include ^
  "%CUDA_PATH%"\lib\x64\nvrtc.lib "%CUDA_PATH%"\lib\x64\cuda.lib

:: Windows — 靜態庫
cl.exe lowered-name.cpp /Felowered-name ^
  /I "%CUDA_PATH%"\include ^
  "%CUDA_PATH%"\lib\x64\nvrtc_static.lib ^
  "%CUDA_PATH%"\lib\x64\nvrtc-builtins_static.lib ^
  "%CUDA_PATH%"\lib\x64\nvptxcompiler_static.lib ^
  "%CUDA_PATH%"\lib\x64\cuda.lib user32.lib Ws2_32.lib
```

上一章：[[CUDA-NVRTC-Ch10-ExampleSAXPY]]｜索引：[[NVRTC/_index|NVRTC 索引]]｜下一章：[[CUDA-NVRTC-Ch12-ExampleGetTypeName]]
