---
title: CUDA NVRTC Ch13 - Example Dynamic Parallelism
source: https://docs.nvidia.com/cuda/archive/12.6.0/nvrtc/index.html#example-dynamic-parallelism
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-12
description: dynamic-parallelism.cpp：NVRTC 編譯 parent/child kernel（rdc），再以 cuLink 連結 cudadevrt 後執行
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - nvrtc
  - example
  - dynamic-parallelism
  - culink
  - nvidia
---

# 第 13 章 Example: Dynamic Parallelism

> 官方章節：13. Example: Dynamic Parallelism（13.1 Dynamic Parallelism Build Instructions）
> 索引：[[NVRTC/_index|NVRTC 索引]]
> 條件說明見 [[CUDA-NVRTC-Ch04-Language]] §4.3；概念見 [[CUDA-Programming-Guide-09-DynamicParallelism]]。

## 程式邏輯（dynamic-parallelism.cpp）

| 階段 | 做的事 |
|------|--------|
| ① 參數 | 命令列第 1 個參數是 **`cudadevrt` 函式庫的完整路徑**（含檔名，Windows 為 `...\cudadevrt.lib`、Linux 為 `/path/to/libcudadevrt.a`）；沒給就印用法並結束 |
| ② GPU 碼 | `child(out, n)`：`out[tid] = tid`；`parent(out, n, numBlocks, numThreads)`：在 device 端 `child<<<numBlocks, numThreads>>>(out, n)` 後 `cudaDeviceSynchronize()` |
| ③ 編譯 | 選項 `--gpu-architecture=compute_35`、`--relocatable-device-code=true`（動態平行需 compute 35+ 且 rdc）|
| ④ 連結 | `cuLinkCreate` → `cuLinkAddFile(..., CU_JIT_INPUT_LIBRARY, argv[1])`（加入 cudadevrt）→ `cuLinkAddData(..., CU_JIT_INPUT_PTX, ptx, ptxSize, ...)` → `cuLinkComplete` 取得 cubin |
| ⑤ 載入執行 | `cuModuleLoadData(&module, cubin)` → `cuModuleGetFunction(&kernel, module, "parent")` → 以 1 block × 1 thread 啟動 parent，由它在 device 上再啟動 child（32×128 個執行緒）|
| ⑥ 結果 | 取回 `hOut`，應為 0 … n-1 |
| ⑦ 清理 | 釋放記憶體、`cuModuleUnload`、`cuLinkDestroy`、`cuCtxDestroy` |

核心：編譯 → 連結（跟 [[CUDA-NVRTC-Ch10-ExampleSAXPY]] 最大差別）：

```cpp
const char *opts[] = {"--gpu-architecture=compute_35",
                      "--relocatable-device-code=true"};
nvrtcCompileProgram(prog, 2, opts);
// ... 取 ptx ...

CUlinkState linkState;
CUDA_SAFE_CALL(cuLinkCreate(0, 0, 0, &linkState));
// 加入 device runtime 靜態庫
CUDA_SAFE_CALL(cuLinkAddFile(linkState, CU_JIT_INPUT_LIBRARY, argv[1], 0, 0, 0));
// 加入 NVRTC 產生的 relocatable PTX
CUDA_SAFE_CALL(cuLinkAddData(linkState, CU_JIT_INPUT_PTX, (void *)ptx, ptxSize,
                             "dynamic_parallelism.ptx", 0, 0, 0));
size_t cubinSize; void *cubin;
CUDA_SAFE_CALL(cuLinkComplete(linkState, &cubin, &cubinSize));
CUDA_SAFE_CALL(cuModuleLoadData(&module, cubin));   // cubin 由 linkState 擁有，cuLinkDestroy 前有效
```

> `cuLinkComplete` 回傳的 cubin 記憶體由 `linkState` 擁有，須在 `cuLinkDestroy` 之前使用完畢（官方範例也是最後才 `cuLinkDestroy`）；此行為屬 Driver API 的規定，詳見 [[CUDA-DriverAPI-03-ModuleAndExecution]]。

## 13.1 Build Instructions

```bash
# Linux — 共享庫
g++ dynamic-parallelism.cpp -o dynamic-parallelism \
    -I $CUDA_PATH/include -L $CUDA_PATH/lib64 \
    -lnvrtc -lcuda -Wl,-rpath,$CUDA_PATH/lib64

# Linux — 靜態庫
g++ dynamic-parallelism.cpp -o dynamic-parallelism \
    -I $CUDA_PATH/include -L $CUDA_PATH/lib64 \
    -lnvrtc_static -lnvrtc-builtins_static -lnvptxcompiler_static -lcuda \
    -lpthread

# 執行（Linux 例）
./dynamic-parallelism $CUDA_PATH/lib64/libcudadevrt.a
```

```bat
:: Windows — 共享庫
cl.exe dynamic-parallelism.cpp /Fedynamic-parallelism ^
   /I "%CUDA_PATH%\include" ^
   "%CUDA_PATH%"\lib\x64\nvrtc.lib "%CUDA_PATH%"\lib\x64\cuda.lib

:: Windows — 靜態庫
cl.exe dynamic-parallelism.cpp /Fedynamic-parallelism ^
   /I "%CUDA_PATH%"\include ^
   "%CUDA_PATH%"\lib\x64\nvrtc_static.lib ^
   "%CUDA_PATH%"\lib\x64\nvrtc-builtins_static.lib ^
   "%CUDA_PATH%"\lib\x64\nvptxcompiler_static.lib ^
   "%CUDA_PATH%"\lib\x64\cuda.lib user32.lib Ws2_32.lib
```

上一章：[[CUDA-NVRTC-Ch12-ExampleGetTypeName]]｜索引：[[NVRTC/_index|NVRTC 索引]]｜下一章：[[CUDA-NVRTC-Ch14-ExampleDeviceLTO]]
