---
title: CUDA Best Practices Ch4 - Parallelizing Your Application
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-best-practices-guide/index.html#parallelizing-your-application
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-08
description: 找到 hotspot 後選擇平行化方式的決策：函式庫、編譯器指示、手寫 kernel
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - best-practices
  - parallelization
  - nvidia
---

# 第 4 章 Parallelizing Your Application

這一章很短：已經用 [[CUDA-BestPractices-03-ApplicationProfiling]] 找出 hotspot 之後，下一步是**選擇平行化的方式**。具體的三種作法放在第 5 章 [[CUDA-BestPractices-05-GettingStarted]]。

## 策略選擇決策流程

```
有無對應 GPU 函式庫？
    ↓ 是 → 用函式庫（cuBLAS/cuFFT/Thrust）✅ 最省力
    ↓ 否
能否用編譯器指示（OpenACC）？
    ↓ 是 → 加 pragma，快速驗證可行性
    ↓ 否（或效能不足）
手寫 CUDA C++ kernel → 最大效能
```


## 相關章節

- [[CUDA-BestPractices-03-ApplicationProfiling]]：先 profile 找 hotspot
- [[CUDA-BestPractices-05-GettingStarted]]：三種策略的內容

---
上一章：[[CUDA-BestPractices-03-ApplicationProfiling]]｜索引：[[BestPractices/_index|Best Practices 索引]]｜下一章：[[CUDA-BestPractices-05-GettingStarted]]
