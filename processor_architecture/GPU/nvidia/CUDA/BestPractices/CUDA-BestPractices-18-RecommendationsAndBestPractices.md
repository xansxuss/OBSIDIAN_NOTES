---
title: CUDA Best Practices Ch18 - Recommendations and Best Practices
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-best-practices-guide/index.html#recommendations-and-best-practices
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-08
description: 整體效能優化三大策略（平行/記憶體/指令）與優化優先順序速查
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - best-practices
  - optimization
  - performance
  - nvidia
---

# 第 18 章 Recommendations and Best Practices

### 18.1 整體效能優化三大策略

```
┌─────────────────────────────────────────────────────┐
│          CUDA 效能優化三大核心策略                     │
├──────────────────┬────────────────────────────────── ┤
│ 1. 最大化平行執行  │ 2. 優化記憶體使用  │ 3. 優化指令使用 │
└──────────────────┴───────────────────┴───────────────┘
```

#### 策略一：最大化平行執行

- **演算法層面**：在演算法設計階段就盡量暴露最大平行度
- **執行配置**：精心選擇每個 kernel 的 grid/block 配置（Occupancy 優化）
- **高層級並行**：
  - 使用 Streams 實現 Device 端的並行執行
  - 最大化 Host-Device 並行（非同步記憶體傳輸 + kernel 重疊）

#### 策略二：優化記憶體使用

```
主機-裝置傳輸最小化  →  Shared Memory 最大化  →  存取模式優化
     (PCIe 瓶頸)         (避免 Global 存取)      (Coalescing)
```

- **優先減少 Host↔Device 傳輸**：PCIe 頻寬（~16 GB/s）遠低於 HBM2（~898 GB/s）
- **儘量用 Shared Memory** 代替重複的 Global Memory 存取
- **有時最佳優化是重算而非傳輸**：若重算比傳輸便宜就重算
- **記憶體存取模式**：有效頻寬可相差一個數量級
  - Global Memory：存取延遲數百 clock cycles，Coalescing 至關重要
  - Shared Memory：只有在 bank conflict 嚴重時才值得優化

#### 策略三：優化指令使用

- **避免低 throughput 算術指令**（如 `__fdividef` 替代除法）
- **以精度換速度**（在不影響結果時）：
  - 用 intrinsic（`__sinf`）代替標準函式（`sinf`）
  - 用 `float` 代替 `double`
- **控制流**：SIMT 特性使 warp 內的分歧代價高昂，盡量減少 warp divergence


## 優化優先順序快速參考

| 優先級 | 類別 | 建議 |
|--------|------|------|
| **High** | 資料傳輸 | 最小化 Host↔Device 傳輸 |
| **High** | 記憶體存取 | 確保 Global Memory Coalescing |
| **High** | 控制流 | 避免 Warp Divergence |
| **Medium** | Occupancy | 調整 block size 至最佳 Occupancy |
| **Medium** | Shared Memory | 消除 Bank Conflict |
| **Medium** | 指令 | 使用 intrinsic，float 代替 double |
| **Low** | 暫存器 | `-maxrregcount` 微調（需 profiling 確認） |

> 完整優先級清單可從 [[CUDA-BestPractices-03-ApplicationProfiling]] 的 APOD 流程開始，依 profiling 結果決定優化順序。

相關：nvcc 旗標見 [[CUDA-BestPractices-19-NvccCompilerSwitches]]。

---
上一章：[[CUDA-BestPractices-17-DeploymentInfrastructureTools]]｜索引：[[BestPractices/_index|Best Practices 索引]]｜下一章：[[CUDA-BestPractices-19-NvccCompilerSwitches]]
