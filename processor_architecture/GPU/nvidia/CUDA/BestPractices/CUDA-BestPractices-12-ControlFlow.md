---
title: CUDA Best Practices Ch12 - Control Flow
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-best-practices-guide/index.html#control-flow
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-08
description: Warp 發散、Short Branch 例外、Independent Thread Scheduling 與 Branch Predication
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - best-practices
  - warp-divergence
  - predication
  - nvidia
---

# 第 12 章 Control Flow

### 12.1 分支與 Warp 發散（Branch Divergence）

> 🔴 **High Priority**：避免同一個 Warp 內的 Thread 走不同的執行路徑。

**Warp 發散的代價**：
- SIMT 架構下，同一 Warp 的 Thread 必須循序執行不同路徑
- 每增加一個發散路徑，該 Warp 的總指令數就增加

**最小化發散的技巧**：

確保控制條件與 Warp 邊界**對齊**（以 warp size = 32 為單位）：

```c
// 好：控制條件以 Warp 為單位切割，不造成發散
if (threadIdx.x / warpSize < threshold) {
    // 整個 Warp 走同一路徑
}

// 壞：odd/even 交錯，每個 Warp 都發散
if (threadIdx.x % 2 == 0) {
    // 偶數 thread 走這裡
}
```

**Short Branches 的例外**：
- 只有少數指令的分支通常只造成**邊際效能損失**
- 編譯器可能使用 **Branch Predication** 避免實際跳轉（見下節）

**Volta 架構後的 Independent Thread Scheduling**：
- Warp 可以在資料相依的條件分支之外保持發散狀態
- 使用 `__syncwarp()` 確保 Warp 在後續指令前重新收斂

---

### 12.2 Branch Predication

> 🟢 **Low Priority**：讓編譯器容易使用 Branch Predication 替代迴圈或條件語句。

**Predication 機制**：
- 不跳轉，而是讓所有指令都被排程執行
- 每個指令攜帶 per-thread 的 predicate（true/false）
- Predicate = false 的指令：不寫入結果、不讀取運算元、不計算位址

**強制迴圈展開（Unroll）**：
```c
#pragma unroll
for (int i = 0; i < N; i++) {
    // ...
}
```

> 編譯器只在分支控制的指令數低於某個閾值時才使用 Predication 替代 Branch。


## 相關章節

- [[CUDA-BestPractices-10-ExecutionConfigurationOptimizations]]：Warp 相關的執行配置

---
上一章：[[CUDA-BestPractices-11-InstructionOptimization]]｜索引：[[BestPractices/_index|Best Practices 索引]]｜下一章：[[CUDA-BestPractices-13-DeployingCUDAApplications]]
