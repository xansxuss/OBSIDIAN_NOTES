---
title: CUDA Runtime API - Error Handling
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-runtime-api/group__CUDART__ERROR.html
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-07
description: CUDA Runtime 錯誤處理 API、常見錯誤碼分類、cudaGetLastError 與 cudaPeekAtLastError 差異，以及錯誤處理樣板
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - runtime-api
  - error-handling
  - cudaError_t
  - nvidia
---

# Error Handling (6.4)

## 核心 API

```cpp
// 取得並清除上一個 CUDA 錯誤（該執行緒的 error flag）
cudaError_t cudaGetLastError(void);

// 查看但不清除上一個 CUDA 錯誤
cudaError_t cudaPeekAtLastError(void);

// 取得錯誤的名稱字串
const char* cudaGetErrorName(cudaError_t error);

// 取得錯誤的描述字串
const char* cudaGetErrorString(cudaError_t error);
```

| 函式 | 清除 error flag | 用途 |
|------|-----------------|------|
| `cudaGetLastError()` | ✅ | 一般錯誤檢查，呼叫後 flag 重設 |
| `cudaPeekAtLastError()` | ❌ | 只查看，不影響後續 `GetLastError` |

## Kernel Launch 後的錯誤處理

Kernel 回傳 `void`，launch 配置錯誤是**同步**的，kernel 執行錯誤是**非同步**的：

```cpp
// 同步錯誤（launch 參數錯誤）：直接從 launch 語法後的 GetLastError 取得
kernel<<<blocks, threads, smem, stream>>>(args...);
cudaError_t launchErr = cudaGetLastError();
if (launchErr != cudaSuccess) {
    fprintf(stderr, "Launch error: %s\n", cudaGetErrorString(launchErr));
}

// 非同步錯誤（kernel 執行期錯誤，如越界存取）：需同步後才能偵測
cudaDeviceSynchronize();
cudaError_t asyncErr = cudaGetLastError();
if (asyncErr != cudaSuccess) {
    fprintf(stderr, "Async kernel error: %s\n", cudaGetErrorString(asyncErr));
}
```

## 實用錯誤處理巨集

```cpp
// 方法一：自訂 CHECK 巨集
#define CUDA_CHECK(call) do {                                          \
    cudaError_t _e = (call);                                           \
    if (_e != cudaSuccess) {                                           \
        fprintf(stderr, "CUDA error %s:%d: %s (%d)\n",                \
                __FILE__, __LINE__, cudaGetErrorString(_e), _e);       \
        exit(EXIT_FAILURE);                                            \
    }                                                                  \
} while(0)

// 使用
CUDA_CHECK(cudaMalloc(&ptr, size));
CUDA_CHECK(cudaMemcpy(dst, src, size, cudaMemcpyHostToDevice));

// 方法二：CUDA Samples 提供的 helper（推薦用於範例程式）
#include <helper_cuda.h>
checkCudaErrors(cudaMalloc(&ptr, size));
```

## 常見錯誤碼

### 初始化類

| 錯誤碼 | 說明 |
|--------|------|
| `cudaSuccess` (0) | 成功 |
| `cudaErrorNoDevice` | 系統無 CUDA 裝置 |
| `cudaErrorInsufficientDriver` | 驅動版本不足 |
| `cudaErrorInitializationError` | CUDA 初始化失敗 |
| `cudaErrorDeviceUnavailable` | 裝置目前不可用 |

### 記憶體類

| 錯誤碼 | 說明 |
|--------|------|
| `cudaErrorMemoryAllocation` | 記憶體分配失敗（OOM） |
| `cudaErrorInvalidDevicePointer` | 無效的裝置指標 |
| `cudaErrorInvalidHostPointer` | 無效的 Host 指標 |

### 參數/設定類

| 錯誤碼 | 說明 |
|--------|------|
| `cudaErrorInvalidValue` | 傳入非法參數值 |
| `cudaErrorInvalidDevice` | 裝置編號無效 |
| `cudaErrorInvalidResourceHandle` | Stream/Event handle 無效 |
| `cudaErrorInvalidConfiguration` | Kernel launch 設定無效（block/grid 超出上限） |
| `cudaErrorInvalidPitchValue` | Pitch 對齊值無效 |

### Kernel 執行類

| 錯誤碼 | 說明 |
|--------|------|
| `cudaErrorLaunchFailure` | Kernel 執行時 exception |
| `cudaErrorLaunchOutOfResources` | 資源不足無法 launch（暫存器/Shared Memory 超限） |
| `cudaErrorLaunchTimeout` | Kernel 執行逾時（桌面 GPU 有 TDR） |
| `cudaErrorIllegalAddress` | Kernel 存取無效記憶體位址 |
| `cudaErrorIllegalInstruction` | Kernel 執行非法指令 |

### 相容性類

| 錯誤碼 | 說明 |
|--------|------|
| `cudaErrorCallRequiresNewerDriver` | 需要更新版本的驅動 |
| `cudaErrorNotSupported` | 當前裝置不支援此功能 |
| `cudaErrorUnsupportedLimit` | 不支援指定的 limit 類型 |

### Peer/IPC 類

| 錯誤碼 | 說明 |
|--------|------|
| `cudaErrorPeerAccessAlreadyEnabled` | P2P 存取已啟用 |
| `cudaErrorPeerAccessNotEnabled` | P2P 存取未啟用 |
| `cudaErrorPeerAccessUnsupported` | 裝置不支援 P2P 存取 |

---

## 完整錯誤處理流程範例

```cpp
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

#define CUDA_CHECK(call) cuda_check_error((call), __FILE__, __LINE__)

static void cuda_check_error(cudaError_t e, const char* file, int line) {
    if (e != cudaSuccess) {
        fprintf(stderr, "[CUDA] %s:%d → %s (%s)\n",
                file, line,
                cudaGetErrorString(e),
                cudaGetErrorName(e));
        cudaDeviceReset();
        exit(EXIT_FAILURE);
    }
}

__global__ void myKernel(float* data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) data[idx] *= 2.0f;
}

int main() {
    float *d_data;
    int n = 1024;

    CUDA_CHECK(cudaMalloc(&d_data, n * sizeof(float)));

    // Launch kernel
    int threads = 256;
    int blocks  = (n + threads - 1) / threads;
    myKernel<<<blocks, threads>>>(d_data, n);

    // 1. 檢查 launch 錯誤（同步）
    CUDA_CHECK(cudaGetLastError());

    // 2. 同步並檢查執行時錯誤（非同步）
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaFree(d_data));
    return 0;
}
```

## 注意事項

- 錯誤碼是**每執行緒**（per-thread）的 sticky flag，呼叫 `cudaGetLastError()` 後清除
- 若前一個操作發生錯誤且沒有被清除，下一個 API 呼叫可能也會回傳相同錯誤
- Kernel 錯誤（如越界存取）通常只在下一次**同步** API 呼叫時才浮現
- `cudaErrorNotPermitted`：在 `cudaStreamAddCallback` 的回調中不可呼叫 CUDA API
