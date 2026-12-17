---
title: CUDA Best Practices Ch14 - Understanding the Programming Environment
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-best-practices-guide/index.html#understanding-the-programming-environment
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-08
description: Compute Capability、額外硬體資料、目標架構編譯與 CUDA Runtime API 的兩層結構
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - best-practices
  - compute-capability
  - cuda-runtime
  - nvidia
---

# 第 14 章 Understanding the Programming Environment

### 14.1 CUDA Compute Capability

**定義**：描述 GPU 硬體功能的版本號，包括：
- 支援的指令集
- 最大 Thread per Block 數
- 每個 Multiprocessor 的 Register 數

**向下相容**：高版本 CC 是低版本的超集（如 CC 8.0 完全支援 CC 7.0 的程式）。

**查詢方式**：
```c
cudaDeviceProp prop;
cudaGetDeviceProperties(&prop, deviceId);
printf("Compute Capability: %d.%d\n", prop.major, prop.minor);
```

---

### 14.2 額外硬體資料

有些硬體特性**不由 Compute Capability 描述**，需透過 `cudaGetDeviceProperties()` 查詢：

| 欄位 | 意義 |
|------|------|
| `asyncEngineCount` | 支援的非同步複製引擎數（0=不支援並發 Kernel+Transfer；1=1個方向；2=雙向） |
| `canMapHostMemory` | 是否支援 Zero-Copy 資料傳輸 |
| `concurrentKernels` | 是否支援多 Kernel 並發執行 |

---

### 14.3 目標 Compute Capability 編譯

使用 `nvcc` 的 `-arch`, `-code`, `-gencode` 選項指定目標架構：

```bash
# 針對多個 CC 編譯（Fat Binary）
nvcc -gencode arch=compute_70,code=sm_70 \
     -gencode arch=compute_80,code=sm_80 \
     -gencode arch=compute_89,code=sm_89 \
     mykernel.cu

# 使用 Warp Shuffle 至少需要 CC 3.0
nvcc -arch=sm_30 mykernel.cu
```

---

### 14.4 CUDA Runtime API

**CUDA Runtime** 是 CUDA 程式設計的主要介面，提供隱式管理：
- Device 管理
- Context 管理（無需手動建立/銷毀）
- 記憶體管理
- Kernel 載入與參數設定

**兩層 API**：
| API | 標頭檔 | 特性 |
|-----|--------|------|
| C-style functions | `cuda_runtime_api.h` | 底層，完整控制 |
| C++ wrappers | `cuda_runtime.h` | 便利，建在 C API 之上 |

**依賴關係**：
- `nvcc` 生成的 host code 使用 CUDA Runtime
- cuBLAS, cuFFT 等 CUDA Toolkit 函式庫內部使用 CUDA Runtime
- → 所有連結這些函式庫的程式都依賴 CUDA Runtime

> 相比 CUDA Driver API，Runtime API 大幅簡化開發（隱式 Init、Context、Module 管理）。


## 相關章節

- [[CUDA-BestPractices-15-CUDACompatibility]]：Compute Capability 相容性詳細策略
- [[CUDA-RuntimeAPI-01-ConceptsAndBehavior]]、[[DriverAPI/_index|Driver API 索引]]：Runtime 與 Driver API 的差異

---
上一章：[[CUDA-BestPractices-13-DeployingCUDAApplications]]｜索引：[[BestPractices/_index|Best Practices 索引]]｜下一章：[[CUDA-BestPractices-15-CUDACompatibility]]
