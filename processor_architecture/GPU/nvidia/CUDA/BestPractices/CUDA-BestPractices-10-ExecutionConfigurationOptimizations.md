---
title: "CUDA C Best Practices Guide Ch10 - Execution Configuration Optimizations"
source: "https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-best-practices-guide/index.html#execution-configuration-optimizations"
author: ""
published: ""
created: 2026-11-07
description: "CUDA 執行配置優化：Occupancy 計算、Block/Grid 大小選擇原則、Shared Memory 與 Occupancy 的平衡、Concurrent Kernel Execution 與多 Context 管理。"
categorization: "GPU/CUDA/效能優化"
tags:
  - CUDA
  - BestPractices
  - Occupancy
  - 執行配置
  - 並發執行
---

## 章節概覽

關鍵目標：讓 GPU 上所有 Multiprocessor（SM）保持忙碌。
核心概念：**Occupancy（佔用率）**——影響延遲隱藏效果。

---

## 10.1 Occupancy（佔用率）

**定義**：每個 SM 上活躍 Warp 數 / SM 最大可容納 Warp 數

**為什麼重要**：CUDA thread 指令是循序執行的，只有當一個 Warp 等待記憶體或其他延遲時，切換到其他 Warp 才能隱藏延遲（Latency Hiding）。

**關鍵認知**：
- 高 Occupancy ≠ 高效能（超過某個閾值後無明顯提升）
- 低 Occupancy 一定會影響記憶體延遲隱藏，造成效能下降
- Occupancy 66% → 100% 通常**不**帶來同等的 1.5× 效能提升

**影響 Occupancy 的三大資源**（同時受限）：
1. Register 數量
2. Shared Memory 大小
3. Thread 數量

---

### 10.1.1 計算 Occupancy

**Register 與 Occupancy 的關係（Compute Capability 7.0 範例）**：

| SM 規格 | 值 |
|--------|---|
| 每 SM 可用 Register 總數 | 65,536（32-bit） |
| 每 SM 最大同時 Thread 數 | 2,048（64 warps × 32 threads） |
| 100% Occupancy 下每 Thread 最大 Register 數 | 32 |

**範例**（CC 7.0）：
- 128-thread block，每 Thread 37 Registers → Occupancy **75%**（12個 block）
- 320-thread block，每 Thread 37 Registers → Occupancy **63%**（4個 block）

**注意**：Register 分配以 Warp 為單位，向上取整至 256 Registers/Warp。

**工具**：
- `nvcc --ptxas-options=-v`：報告每個 Kernel 使用的 Register 數
- **CUDA_Occupancy_Calculator.xls**：CUDA Toolkit 內的 Excel 試算表工具
- **NVIDIA Nsight Compute**：Occupancy 區段顯示詳細分析
- **API**：`cudaOccupancyMaxActiveBlocksPerMultiprocessor()`（動態選擇 Launch 配置）

---

## 10.2 隱藏 Register 相依延遲

> 💡 **Medium Priority**：維持足夠的活躍 Thread 數（即足夠的 Occupancy）以隱藏 Register 相依延遲。

- 大多數算術指令延遲：**~4 cycles**（CC 7.0）
- 解法：執行其他 Warp 的指令來填充等待週期

---

## 10.3 Thread 與 Block 大小啟發式原則

> 💡 **Medium Priority**：每個 Block 的 Thread 數應為 **32 的倍數**（Warp size），以確保計算效率與 Coalescing。

### Grid Size（Blocks per Grid）選擇原則

1. Block 總數 > SM 數量（確保每個 SM 都有工作）
2. 每個 SM 應有多個 Active Block（避免 `__syncthreads()` 等待時 GPU 閒置）
3. 為了未來擴展性，每次 Kernel Launch 的 Block 數應在**數千**以上

### Block Size（Threads per Block）原則

| 原則 | 說明 |
|------|------|
| 必須是 Warp size (32) 的倍數 | 避免計算浪費、利於 Coalescing |
| 最少 64 threads（且有多個 Block 並行）| 確保基本 Occupancy |
| **128~256 threads** | 實驗起點的推薦範圍 |
| 延遲敏感 Kernel | 使用較小 Block（特別是頻繁呼叫 `__syncthreads()` 的情況） |

**重要提醒**：
- 更大的 Block ≠ 更高的 Occupancy（其他資源限制可能先達到瓶頸）
- 低 Occupancy 的 Kernel 有更多 Register 可用 → 減少 spill to Local Memory
- 高 ILP（指令級並行度）的情況下，低 Occupancy 也能完全覆蓋延遲

---

## 10.4 Shared Memory 對 Occupancy 的影響

Shared Memory 的用量會**直接影響 Occupancy**（與 Register 類似）：

**調優技術**：通過增加第三個 Launch 配置參數（動態分配 Shared Memory 大小）來**人為降低** Occupancy，測試 Occupancy 對效能的敏感度：

```c
// 增加 sharedMemSize 而不修改 kernel 本身
kernel<<<grid, block, sharedMemSize>>>(args);
```

**一個 Thread 處理多個 Shared Memory 元素**：
- 當 Block 大小受限（例如無法開 64×64 threads），可讓一個 Thread 處理 Shared Memory 中的 4 個元素
- 好處：每個元素共享的計算只需執行一次（攤銷成本）

---

## 10.5 Concurrent Kernel Execution（多 Kernel 並發）

需求條件：
1. `cudaDeviceProp.concurrentKernels == 1`
2. 使用 **non-default streams**（stream 0 有序列化行為）

```c
cudaStreamCreate(&stream1);
cudaStreamCreate(&stream2);
kernel1<<<grid, block, 0, stream1>>>(data_1);  // stream 1
kernel2<<<grid, block, 0, stream2>>>(data_2);  // stream 2 — 可與 kernel1 並發
```

---

## 10.6 Multiple Context 管理

**Context** = 一個 GPU 的 Process 工作空間（含 Kernel、記憶體、Page Table）。

**問題**：
- 多個 Context 共享同一 GPU → **時間分片（Time-sliced）**
- Context 切換有額外 Memory 與 Time 開銷
- 多 Context 可能阻礙 Concurrent Kernel Execution

**最佳實踐**：同一應用程式避免對同一 GPU 建立多個 Context，改用 **Primary Context**：

```c
// 初始化時
CUcontext ctx;
cuDevicePrimaryCtxRetain(&ctx, dev);

// 執行工作時
cuCtxPushCurrent(ctx);
kernel<<<...>>>(...);
cuCtxPopCurrent(&ctx);

// 結束時
cuDevicePrimaryCtxRelease(dev);
```

> 💡 `nvidia-smi` 可設定 GPU 為 Exclusive Process Mode，限制每個 GPU 只能有一個 Context。

---

## 優先級總結

| 優先級 | 策略 |
|--------|------|
| 🟡 Medium | Thread 數為 Warp size 倍數 |
| 🟡 Medium | 維持足夠 Occupancy 以隱藏 Register 延遲 |
| ⬜ Experiment | 128~256 threads/block 作為起點實驗 |

## 相關章節

- [[CUDA-BestPractices-09-MemoryOptimizations]]：Shared Memory 用量影響 Occupancy
- [[CUDA-BestPractices-11-InstructionOptimization]]：指令級延遲隱藏
