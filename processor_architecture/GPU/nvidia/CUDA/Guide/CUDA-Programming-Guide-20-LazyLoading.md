---
title: "CUDA Programming Guide Ch20 - Lazy Loading"
source: "https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/index.html#lazy-loading"
author: ""
published: ""
created: 2026-11-07
description: "說明 CUDA Lazy Loading 機制：延遲 kernel 載入以節省初始化時間與記憶體用量。"
categorization: "GPU/CUDA/效能最佳化"
tags:
  - CUDA
  - LazyLoading
  - 效能最佳化
  - 模組載入
  - CUDA_MODULE_LOADING
---

## 20.1 什麼是 Lazy Loading？

**Lazy Loading** 將 CUDA 模組和 kernel 的載入時機從程式**初始化階段**延遲到**接近實際執行時**。

### 核心優勢

- 程式通常只用到函式庫中一小部分 kernel
- 減少 GPU 記憶體用量
- 減少 Host 記憶體用量
- **縮短程式啟動時間**（尤其是載入大型函式庫時）

### 啟用方式

```bash
export CUDA_MODULE_LOADING=LAZY
```

---

## 20.1.1 兩個層次的優化

### 優化 1：延遲模組載入（CUDA 11.8）
- **對象**：CUDA Runtime 使用者
- **行為**：程式啟動時不再載入所有模組，改為在第一次使用該模組的 kernel 或變數時才載入
- **例外**：含有 `__managed__` 變數的模組仍在初始化時載入
- Driver API 的 `cuModuleLoad` 使用者不受影響

### 優化 2：延遲 Kernel 載入（CUDA 11.7）
- **對象**：CUDA Runtime 和 Driver API 使用者
- **行為**：`cuModuleLoad*()` 不再立即載入 kernel，改為在 `cuModuleGetFunction()` 被呼叫時才載入
- **例外**：指標存在全域變數中的 kernel 仍在 `cuModuleLoad*()` 時載入
- CUDA Runtime 只在 kernel 第一次被使用/參照時呼叫 `cuModuleGetFunction()`

---

## 20.2 版本需求

### 驅動版本
- 需要 **R515+ 使用者模式函式庫**
- 支援 Forward Compatibility（可在舊版 kernel-mode driver 上運行）
- **沒有 R515+ 就完全沒有 Lazy Loading**，即使 toolkit 版本 ≥ 11.7

### Toolkit 版本
- 優化 2（kernel 延遲載入）：CUDA 11.7
- 優化 1（模組延遲載入）：CUDA 11.8
- 需要將程式以 **CUDA 11.7+ toolkit 重新編譯**並使用 11.7+ 函式庫
- 只有部分函式庫升級到 11.7+ 時，只有那些函式庫才受益

### 編譯器版本
- **不需要特殊編譯器支援**
- 舊版編譯器產生的 SASS/PTX 也完全受益於 Lazy Loading
- 但仍需 11.7+ CUDA Runtime

---

## 20.3 觸發 Kernel 載入的方式

### 自動觸發（建議方式）
直接啟動 kernel 或參照 kernel/變數即可自動觸發載入。

### 手動預載（無需執行 kernel）

**Driver API：**
```cpp
// cuModuleGetFunction() 觸發 lazy loading
CUfunction func;
cuModuleGetFunction(&func, module, "myKernel");
// 此後 myKernel 已載入，可隨時安全啟動
```

**Runtime API：**
```cpp
// 使用 cudaFuncGetAttributes() 預載而不執行
cudaFuncAttributes attrs;
cudaFuncGetAttributes(&attrs, myKernel);
// 不改變 kernel 狀態，僅確保 kernel 已載入
```

---

## 20.4 查詢 Lazy Loading 狀態

```cpp
#include "cuda.h"
#include <assert.h>
#include <iostream>

int main() {
    CUmoduleLoadingMode mode;

    assert(CUDA_SUCCESS == cuInit(0));
    assert(CUDA_SUCCESS == cuModuleGetLoadingMode(&mode));

    std::cout << "CUDA Module Loading Mode is "
              << ((mode == CU_MODULE_LAZY_LOADING) ? "lazy" : "eager")
              << std::endl;
    return 0;
}
```

> 必須先呼叫 `cuInit(0)` 初始化 CUDA 後才能使用 `cuModuleGetLoadingMode()`。

---

## 20.5 採用 Lazy Loading 的潛在問題

### 20.5.1 並行執行假設（死結風險）

**問題場景：**
- Kernel A 在無限迴圈中等待 Kernel B 開始執行
- 啟動 Kernel B 觸發 Lazy Loading
- Lazy Loading 需要 context 同步
- Context 同步等待 Kernel A 結束 → **死結**

**解決方案：**
```bash
# 方案 1：在並行啟動前預載所有 kernel
cudaFuncGetAttributes(&attrs, kernelA);
cudaFuncGetAttributes(&attrs, kernelB);
// 然後再並行啟動

# 方案 2：強制資料 Eager 載入（但 kernel 仍 Lazy）
export CUDA_MODULE_DATA_LOADING=EAGER
```

### 20.5.2 自訂記憶體配置器問題

**問題：** 程式啟動時貪婪佔用所有 VRAM → Lazy Loading 後 kernel 載入時無空間

**解決方案：**
1. 改用 `cudaMallocAsync()` 而非自訂整體分配器
2. 為延遲載入預留緩衝空間
3. 在初始化配置器前先預載所有 kernel

### 20.5.3 自動調優（Autotuning）時序偏差

**問題：** Lazy Loading 使第一次執行包含載入時間，造成計時不準確

**解決方案：**
1. **至少做一次 warmup iteration** 後再量測
2. 量測前先預載目標 kernel

---

## 設定整理

| 情境 | 建議設定 |
|------|----------|
| 一般使用（節省啟動時間）| `CUDA_MODULE_LOADING=LAZY` |
| 偵錯 / 確保一致性 | `CUDA_MODULE_LOADING=EAGER` |
| 只延遲 kernel，資料立即載入 | `CUDA_MODULE_DATA_LOADING=EAGER` |

---

## 相關章節

- [[CUDA-Programming-Guide-18-EnvironmentVariables]]：`CUDA_MODULE_LOADING` 環境變數
- [[CUDA-Programming-Guide-03-ProgrammingInterface]]：模組管理 API
