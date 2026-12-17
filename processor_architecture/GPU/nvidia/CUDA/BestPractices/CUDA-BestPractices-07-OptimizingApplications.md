---
title: "CUDA C Best Practices Guide Ch07 - Optimizing CUDA Applications"
source: "https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-best-practices-guide/index.html#optimizing-cuda-applications"
author: ""
published: ""
created: 2026-11-07
description: "CUDA 優化概覽：迭代優化流程與優化層次（資料傳輸、記憶體、指令）的整體架構。"
categorization: "GPU/CUDA/最佳實踐"
tags:
  - CUDA
  - BestPractices
  - 效能優化
  - 優化策略
---

## 優化是迭代過程

與 APOD 整體循環一致，優化本身也是循環：

```
識別優化機會 → 套用並測試 → 驗證加速效果 → 重複
```

無需事先熟記所有優化技巧，可以邊學邊套用（增量式優化）。

## 優化層次（由高到低）

| 層次 | 重要性 | 相關章節 |
|------|-------|---------|
| 重疊資料傳輸與計算 | ⭐⭐⭐⭐⭐ | [[CUDA-BestPractices-09-MemoryOptimizations]] |
| 全域記憶體存取 Coalescing | ⭐⭐⭐⭐⭐ | [[CUDA-BestPractices-09-MemoryOptimizations]] |
| Shared Memory 使用 | ⭐⭐⭐⭐ | [[CUDA-BestPractices-09-MemoryOptimizations]] |
| 執行配置（block/grid 大小） | ⭐⭐⭐⭐ | [[CUDA-BestPractices-10-ExecutionConfigurationOptimizations]] |
| 指令優化 | ⭐⭐⭐ | [[CUDA-BestPractices-11-InstructionOptimization]] |
| 控制流（分支發散） | ⭐⭐⭐ | [[CUDA-BestPractices-12-ControlFlow]] |
| 浮點精度調整 | ⭐⭐ | [[CUDA-BestPractices-06-GettingRightAnswer]] |

## 工具引導優化

profiling 工具是優化的指南針：
- **Nsight Compute** → 指出 kernel 瓶頸（memory bound / compute bound）
- **Nsight Systems** → 找出 CPU-GPU 傳輸、同步等系統級瓶頸
- 工具建議的「下一步優化」通常指向本指南的對應章節

## 相關章節

詳細優化技術分散在後續各章：
- Ch08：[[CUDA-BestPractices-08-PerformanceMetrics]]
- Ch09：[[CUDA-BestPractices-09-MemoryOptimizations]]
- Ch10：[[CUDA-BestPractices-10-ExecutionConfigurationOptimizations]]
- Ch11：[[CUDA-BestPractices-11-InstructionOptimization]]
- Ch12：[[CUDA-BestPractices-12-ControlFlow]]
