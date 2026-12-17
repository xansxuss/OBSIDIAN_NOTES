---
title: CUDA Driver API - Module、Library 與 Kernel 執行控制
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-driver-api/group__CUDA__MODULE.html
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-08
description: cuModuleLoad、JIT 選項、CUlibrary、cuLaunchKernel/cuLaunchKernelEx、Cooperative Launch 與 Occupancy API
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - driver-api
  - module
  - cuLaunchKernel
  - jit
  - occupancy
  - nvidia
---

# Module / Library / Execution / Occupancy（6.10、6.12、6.22、6.25）

> Runtime 對照：[[CUDA-RuntimeAPI-06-ExecutionAndOccupancy]]；JIT 快取環境變數見 [[CUDA-BestPractices-17-DeploymentInfrastructureTools]]

## 為什麼 Driver API 的 kernel 啟動比較複雜？

Runtime 的 `<<<>>>` 由 nvcc 展開成註冊 + launch；Driver API 沒有編譯器幫忙，必須自己：

1. 把 `.cubin` / `.ptx` / `.fatbin` 載入成 `CUmodule`
2. 用函式名稱取得 `CUfunction`
3. 組好參數陣列後 `cuLaunchKernel`

## Module 管理（6.10）

```cpp
CUmodule mod;
CU_CHECK(cuModuleLoad(&mod, "kernels.cubin"));         // 從檔案（cubin / ptx / fatbin）
// CU_CHECK(cuModuleLoadData(&mod, imageInMemory));    // 從記憶體映像
// CU_CHECK(cuModuleLoadDataEx(&mod, ptxText, n, opts, optVals));  // 附 JIT 選項

CUfunction fn;
CU_CHECK(cuModuleGetFunction(&fn, mod, "vecAdd"));     // 名稱需為 extern "C" 或 mangled 名

// 取得 module 內的全域變數 / __constant__ 符號
CUdeviceptr gptr; size_t gbytes;
CU_CHECK(cuModuleGetGlobal(&gptr, &gbytes, mod, "g_table"));

CU_CHECK(cuModuleUnload(mod));                         // 動態卸載（Runtime 做不到）
```

- 用 `extern "C" __global__` 避免 C++ name mangling，`cuModuleGetFunction` 才能直接用原名
- 取得 PTX / cubin：`nvcc -cubin -arch=sm_80 k.cu` 或 `nvcc -ptx k.cu`
- PTX 載入時由 driver **JIT 編譯**成該裝置的 SASS，結果快取於 `~/.nv/ComputeCache`

### JIT 編譯選項（`cuModuleLoadDataEx` / `cuLinkCreate`）

| 選項 | 說明 |
|------|------|
| `CU_JIT_MAX_REGISTERS` | 限制每 thread 暫存器數 |
| `CU_JIT_THREADS_PER_BLOCK` | 提示 block 大小 |
| `CU_JIT_OPTIMIZATION_LEVEL` | 0–4，預設 4 |
| `CU_JIT_TARGET` / `CU_JIT_TARGET_FROM_CUCONTEXT` | 指定目標 CC |
| `CU_JIT_INFO_LOG_BUFFER` / `CU_JIT_ERROR_LOG_BUFFER` | 取得編譯日誌 |
| `CU_JIT_LOG_VERBOSE` | 詳細日誌 |

### 執行期連結（Linker）

```cpp
CUlinkState ls;
CU_CHECK(cuLinkCreate(0, nullptr, nullptr, &ls));
CU_CHECK(cuLinkAddData(ls, CU_JIT_INPUT_PTX, ptxA, ptxALen, "a.ptx", 0, nullptr, nullptr));
CU_CHECK(cuLinkAddFile(ls, CU_JIT_INPUT_LIBRARY, "libdevice_utils.a", 0, nullptr, nullptr));
void* cubin; size_t cubinSize;
CU_CHECK(cuLinkComplete(ls, &cubin, &cubinSize));
CU_CHECK(cuModuleLoadData(&mod, cubin));   // cubin 記憶體由 ls 擁有
CU_CHECK(cuLinkDestroy(ls));               // 銷毀後 cubin 失效，載入需在此之前
```

搭配 NVRTC（`nvrtcCompileProgram`）可在執行期從 CUDA C++ 原始碼產生 PTX / CUBIN，再交給上述流程。

## Library 管理（6.12，CUDA 12.0+）

`CUlibrary` 與 `CUmodule` 的差別：**不綁定 context**，載入一次、各 context 延遲（lazy）取得對應 kernel。多 GPU / 多 context 程式更省事。

```cpp
CUlibrary lib;
CU_CHECK(cuLibraryLoadFromFile(&lib, "kernels.fatbin",
                               nullptr, nullptr, 0, nullptr, nullptr, 0));
CUkernel k;
CU_CHECK(cuLibraryGetKernel(&k, lib, "vecAdd"));

// CUkernel 可直接 cuLaunchKernel（以 CUfunction 轉型）或用 cuKernelGetFunction 轉換
CUfunction f;
CU_CHECK(cuKernelGetFunction(&f, k));   // 針對 current context

CU_CHECK(cuLibraryUnload(lib));
```

## Kernel 啟動（6.22）

```cpp
// vecAdd(const float* a, const float* b, float* c, int n)
CUdeviceptr dA, dB, dC;  int n = 1 << 20;
// ... cuMemAlloc 並複製資料 ...

void* args[] = { &dA, &dB, &dC, &n };      // 每個元素是「參數位址」，不是參數值
unsigned block = 256, grid = (n + block - 1) / block;

CU_CHECK(cuLaunchKernel(fn,
        grid, 1, 1,        // gridDim x,y,z
        block, 1, 1,       // blockDim x,y,z
        0,                 // 動態 shared memory bytes
        stream,            // CUstream（0 = default）
        args,              // kernelParams：void* 陣列
        nullptr));         // extra：替代傳參方式（通常為 nullptr）
```

> 常見錯誤：`args[i]` 填了參數**值**而不是**位址**，或型別大小與 kernel 簽名不一致（`int` vs `size_t`），會得到亂數或 `CUDA_ERROR_INVALID_VALUE`。

### 進階啟動

| API | 用途 |
|-----|------|
| `cuLaunchKernelEx`（CUDA 12.0+） | 以 `CUlaunchConfig` + `CUlaunchAttribute[]` 啟動，可設 cluster、優先權、programmatic dependent launch |
| `cuLaunchCooperativeKernel` | 允許 `grid.sync()`，block 總數須能同時常駐 |
| `cuLaunchCooperativeKernelMultiDevice` | 多 GPU 協作（已不建議） |
| `cuLaunchHostFunc` | 在 stream 中插入 host callback |
| `cuFuncSetAttribute` | 設定動態 shared memory 上限、cache carveout 等 |
| `cuFuncGetAttribute` | 查 `NUM_REGS`、`SHARED_SIZE_BYTES`、`LOCAL_SIZE_BYTES`、`MAX_THREADS_PER_BLOCK` |

```cpp
// Thread Block Cluster（CC 9.0+）
CUlaunchAttribute attr;
attr.id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
attr.value.clusterDim = {2, 1, 1};

CUlaunchConfig cfg = {};
cfg.gridDimX = grid; cfg.gridDimY = 1; cfg.gridDimZ = 1;
cfg.blockDimX = block; cfg.blockDimY = 1; cfg.blockDimZ = 1;
cfg.sharedMemBytes = 0; cfg.hStream = stream;
cfg.attrs = &attr; cfg.numAttrs = 1;
CU_CHECK(cuLaunchKernelEx(&cfg, fn, args, nullptr));
```

```cpp
// 突破預設 48KB 動態 shared memory（需 opt-in）
CU_CHECK(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 96 * 1024));
```

## Occupancy（6.25）

```cpp
int numBlocks = 0;
CU_CHECK(cuOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocks, fn, block, /*dynSmem=*/0));

int minGrid = 0, bestBlock = 0;
CU_CHECK(cuOccupancyMaxPotentialBlockSize(&minGrid, &bestBlock, fn,
                                          nullptr /*dynSmem 計算函式*/, 0, 0));
```

- `...BlockSizeVariableSMem`：動態 shared memory 隨 block size 改變時使用（傳入 `CUoccupancyB2DSize` callback）
- `cuOccupancyMaxPotentialClusterSize` / `cuOccupancyMaxActiveClusters`：Cluster 版本

## Runtime 與 Driver 啟動方式對照

| 工作 | Runtime | Driver |
|------|---------|--------|
| 載入 kernel | 自動 | `cuModuleLoad` → `cuModuleGetFunction` |
| 啟動 | `k<<<g,b,s,st>>>(...)` | `cuLaunchKernel(f, g, b, s, st, args, 0)` |
| 查暫存器數 | `cudaFuncGetAttributes` | `cuFuncGetAttribute(NUM_REGS)` |
| 卸載 | 不可 | `cuModuleUnload` |
