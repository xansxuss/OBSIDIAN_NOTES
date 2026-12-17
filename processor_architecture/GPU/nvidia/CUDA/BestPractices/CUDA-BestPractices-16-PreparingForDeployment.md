---
title: CUDA C Best Practices Guide Ch16 - Preparing for Deployment
source: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-07
description: 測試 CUDA 可用性、錯誤處理、Fat Binary 多架構編譯與 CUDA Runtime 靜態/動態連結部署策略
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - deployment
  - error-handling
  - fat-binary
  - linking
  - nvidia
---

# Ch16 - Preparing for Deployment

## 16.1 測試 CUDA 可用性

應用程式在初始化時應測試 CUDA 是否可用，並在不可用時優雅降級為 CPU 路徑。

```cpp
int deviceCount;
cudaError_t e = cudaGetDeviceCount(&deviceCount);

if (e == cudaErrorNoDevice) {
    // 無 CUDA 裝置
} else if (e == cudaErrorInsufficientDriver) {
    // 驅動版本不足
} else {
    // 正常，可選擇裝置
    cudaChooseDevice(&device, &prop);
}
```

| 錯誤碼 | 意義 |
|--------|------|
| `cudaErrorNoDevice` | 系統無 CUDA 裝置 |
| `cudaErrorInsufficientDriver` | 驅動版本不支援 |

---

## 16.2 錯誤處理

### 基本規則

- **所有 CUDA API** 均回傳 `cudaError_t`，必須逐一檢查
- **Kernel 函式** 回傳 `void`，需在 launch 後呼叫 `cudaGetLastError()` 取得非同步錯誤

```cpp
// kernel launch 後立即檢查
kernel<<<blocks, threads>>>(args);
cudaError_t err = cudaGetLastError();
if (err != cudaSuccess) {
    fprintf(stderr, "Kernel launch failed: %s\n", cudaGetErrorString(err));
}

// 若需同步後確認執行錯誤
cudaDeviceSynchronize();
err = cudaGetLastError();
```

### 輔助巨集

CUDA Samples 提供的 `samples/common/inc/helper_cuda.h` 內含 `checkCudaErrors()` 巨集，可包裝所有 CUDA API 呼叫，自動印出檔案名稱、行號與錯誤訊息。

```cpp
#include <helper_cuda.h>
checkCudaErrors(cudaMalloc(&d_data, size));
```

---

## 16.3 建置最大相容性的 Fat Binary

為確保應用程式可在各種 GPU 架構上執行，使用 **Fat Binary**（胖二進位）封裝多份 cubin 與 PTX。

### `-gencode` 旗標語法

```bash
nvcc -gencode arch=compute_70,code=sm_70 \
     -gencode arch=compute_80,code=sm_80 \
     -gencode arch=compute_89,code=sm_89 \
     -gencode arch=compute_89,code=compute_89 \
     mykernel.cu -o myapp
```

| 組合 | 用途 |
|------|------|
| `arch=compute_X,code=sm_X` | 為 CC X.0 生成 cubin |
| `arch=compute_X,code=compute_X` | 嵌入 PTX，供未來 GPU JIT 編譯 |

### 注意事項

- `-arch=sm_XX` 是 `-gencode arch=compute_XX,code=sm_XX` 的簡寫
- **不可**在同一命令使用多個 `-arch=` 選項（只有 `-gencode` 支援多架構）
- 最後一組 `code=compute_XX` 保留 PTX → 前向相容性 ([[CUDA-BestPractices-15-CUDACompatibility]])

---

## 16.4 分發 CUDA Runtime

### 靜態連結（預設，推薦）

```bash
nvcc myapp.cu -o myapp   # nvcc 5.5+ 預設靜態連結
```

- 優點：單一可執行檔，無需隨附 `libcudart.so`
- 缺點：執行檔較大

### 動態連結

```bash
nvcc myapp.cu --cudart=shared -o myapp
```

- 需隨應用程式附上 `libcudart.so`（Linux）/ `cudart64_XX.dll`（Windows）
- 適用於多個程式共用同一 CUDA Runtime 版本的情境

---

## 16.4.1 函式庫重新分發

若應用程式動態連結 CUDA 函式庫，部署時需同時附上對應的共享函式庫檔案。

### 各平台函式庫識別

| 平台 | 工具 | 範例輸出 |
|------|------|---------|
| Linux | `objdump -p libfoo.so \| grep SONAME` | `SONAME libcudart.so.12` |
| macOS | `otool -L libfoo.dylib` | `@rpath/libcudart.12.dylib` |
| Windows | `dumpbin /IMPORTS app.exe` | `cudart64_120.dll` |

### rpath 設定（Linux/macOS）

確保應用程式在同目錄下能找到動態函式庫：

```bash
# Linux
nvcc ... -Xlinker "-rpath '$ORIGIN'" -o myapp

# macOS
nvcc ... -Xlinker "-rpath @executable_path" -o myapp
```

> `$ORIGIN` 表示可執行檔所在目錄，使函式庫與程式放在同一資料夾即可運作，無需修改系統 LD_LIBRARY_PATH。

---

## 重點整理

| 主題 | 建議做法 |
|------|---------|
| CUDA 可用性測試 | `cudaGetDeviceCount()` + 錯誤碼判斷，不可用時降級 CPU |
| 錯誤處理 | 每個 API 呼叫後檢查，kernel 後加 `cudaGetLastError()` |
| 多架構支援 | Fat Binary 搭配 `-gencode`，包含最新 PTX 以保前向相容 |
| Runtime 連結 | 優先靜態連結；動態連結需設 rpath 並附帶 libcudart |
