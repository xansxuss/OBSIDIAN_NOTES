---
title: CUDA Best Practices Ch5 - Getting Started
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-best-practices-guide/index.html#getting-started
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-08
description: 三種平行化入門策略：GPU 函式庫、平行化編譯器指示(OpenACC)、直接撰寫 CUDA C++ kernel
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - best-practices
  - cublas
  - openacc
  - thrust
  - nvidia
---

# 第 5 章 Getting Started

決策流程見 [[CUDA-BestPractices-04-ParallelizingYourApplication]]。

### 5.1 策略一：使用 GPU 優化函式庫（最快）

直接替換標準函式庫呼叫，幾乎免修改程式碼：

| CUDA 函式庫 | 對應功能 | 適用情境 |
|-----------|---------|---------|
| **cuBLAS** | 線性代數（BLAS） | 矩陣運算、深度學習 |
| **cuFFT** | 快速傅立葉轉換（FFTW API 相似） | 訊號/影像處理 |
| **cuSPARSE** | 稀疏矩陣運算 | 科學計算 |
| **cuDNN** | 深度神經網路 | AI 推論/訓練 |
| **cuRAND** | 隨機數生成 | 蒙特卡羅模擬 |
| **Thrust** | 平行 STL（sort、scan、reduce） | 通用資料平行操作 |

**Thrust 範例：**
```cpp
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <thrust/reduce.h>

thrust::device_vector<float> d_vec(1000000);
// 填入資料...

// GPU 排序（自動選擇最佳演算法）
thrust::sort(d_vec.begin(), d_vec.end());

// GPU 加總
float sum = thrust::reduce(d_vec.begin(), d_vec.end(), 0.0f);
```

> **優先考慮函式庫**：若應用已使用 BLAS/FFT，換 cuBLAS/cuFFT 通常只需幾行改動，就能獲得顯著加速。

---

### 5.2 策略二：平行化編譯器指示（OpenACC）

用 pragma 標記平行化區域，不需大幅重寫：

```c
// OpenACC：標記迴圈為 GPU 並行
#pragma acc parallel loop
for (int i = 0; i < N; i++) {
    result[i] = a[i] * b[i] + c[i];
}
```

**優點**：
- 保留原始 C/C++/Fortran 程式碼結構
- 編譯器自動處理資料傳輸
- 可在 CPU 和 GPU 之間快速切換驗證

**限制**：
- 自動優化效果有限，複雜 kernel 效能不及手寫
- 需要支援 OpenACC 的編譯器（PGI/NVHPC、GCC）

---

### 5.3 策略三：直接撰寫 CUDA C++ Kernel（最大彈性）

當函式庫和指示無法滿足需求時，手寫 kernel：

```cuda
// 識別 hotspot 後，將其提取為 CUDA kernel
__global__ void genTimeStep(float* data, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        data[i] = computeTimeStep(data[i]);  // 原本的序列邏輯
    }
}

// 在 host 端呼叫（幾乎不需要改動其他程式碼）
genTimeStep<<<(n+255)/256, 256>>>(d_data, n);
```

**適用時機**：
- 程式大部分時間集中在少數函式
- 函式庫沒有對應功能
- 需要最高效能、完全掌控 memory layout

**應對「flat profile」問題**：
- 若時間均勻分散在大量函式 → 需要較多重構
- 重構以暴露資料平行性，長期對 CPU 也有益


## 相關章節

- [[CUDA-BestPractices-03-ApplicationProfiling]]：先 profile 找 hotspot
- [[CUDA-BestPractices-10-ExecutionConfigurationOptimizations]]：kernel 執行配置優化
- [[CUDA-RuntimeAPI-01-ConceptsAndBehavior]]：CUDA Runtime API 完整參考

---
上一章：[[CUDA-BestPractices-04-ParallelizingYourApplication]]｜索引：[[BestPractices/_index|Best Practices 索引]]｜下一章：[[CUDA-BestPractices-06-GettingRightAnswer]]
