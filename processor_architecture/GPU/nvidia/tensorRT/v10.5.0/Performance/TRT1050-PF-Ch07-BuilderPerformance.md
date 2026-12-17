---
title: TensorRT 10.5.0 Performance - 最佳化 Builder 效能
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/builder-performance.html
author:
published:
created: 2026-11-20
description: 減少 TensorRT Engine Build 時間的兩大方法：Timing Cache 重複利用與 Builder Optimization Level 調整。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/Performance
tags:
  - TensorRT
  - BuilderPerformance
  - TimingCache
  - 建置最佳化
---

# 最佳化 Builder 效能

TensorRT Build 階段會評測每一層的所有可用戰術以找出最快的推論 Engine，模型層數多或拓撲複雜時 Build 時間會很長。

---

## 1. Timing Cache

**原理：** TRT 為每一層建立計時快取，避免重複評測相同設定的層。

**快取有效範圍（以下全部相同時才命中）：**
- 目標裝置（GPU）
- CUDA 版本
- TensorRT 版本
- 影響層實作的 BuilderConfig 參數（如 `BuilderFlag::kTF32`、`BuilderFlag::kREFIT`）

**使用方式：**

```cpp
// 從序列化 buffer 載入 Timing Cache（size=0 則建立全新空快取）
ITimingCache* cache = config->createTimingCache(cacheFile.data(), cacheFile.size());

// 附加到 BuilderConfig（第二參數 false = 不忽略已有快取）
config->setTimingCache(*cache, false);

// Build Engine...

// Build 後序列化快取供下次使用
IHostMemory* serializedCache = cache->serialize();
```

**停用 JIT 編譯快取（Compilation Cache）：**

```cpp
// 預設會隨 Timing Cache 一起序列化；可選擇停用
config->setFlag(BuilderFlag::kDISABLE_COMPILATION_CACHE);
```

**支援的層類型（目前）：**
Convolution、Deconvolution、Pooling、SoftMax、MatrixMultiply、ElementWise、Shuffle、Tensor memory layout conversion

> 若 Builder 沒有附加 Timing Cache，TRT 會建立臨時本地快取並在完成後銷毀（不可重複利用）。

---

## 2. Builder Optimization Level

調整 TRT 搜尋更好戰術所花費的時間，預設值為 **3**。

| Optimization Level | Build 時間 | Engine 效能 |
|-------------------|-----------|------------|
| 0 | 最快 | 可能較差 |
| 3（預設） | 適中 | 適中 |
| 5（最高） | 最長 | 可能更好（若找到更優戰術） |

```cpp
// 設為 0（最快 Build，適合開發測試）
config->setBuilderOptimizationLevel(0);

// 設為 5（最長 Build，追求最佳推論效能）
config->setBuilderOptimizationLevel(5);
```

---

## 建議策略

| 情境 | 建議 |
|------|------|
| 開發／快速驗證 | `OptimizationLevel=0`，不用 Timing Cache |
| 相同模型多次 Build | 序列化 Timing Cache 並重複使用 |
| 追求最佳效能 | `OptimizationLevel=5`，搭配 Timing Cache 加速 |
| CI/CD 環境 | 保存 Timing Cache 於 artifact，每次 Build 載入 |

---

## 相關筆記

- [[TRT1050-PF-Ch04-Optimization]] — 推論最佳化策略（確定性戰術選擇）
- [[TRT1050-PF-Ch06-AccuracyBuilder]] — 模型精度提升（Editable Timing Cache）
- [[TRT1050-AP-Ch01-CAPI]] — C++ API 完整參考
