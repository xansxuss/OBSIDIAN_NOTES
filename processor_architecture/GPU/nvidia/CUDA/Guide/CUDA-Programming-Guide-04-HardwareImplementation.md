---
title: CUDA Programming Guide 04 - Hardware Implementation
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/index.html
author:
published:
created: 2026-11-07
description: CUDA 12.6 硬體實作：SIMT 架構、Warp 執行模型、Hardware Multithreading
categorization: processor_architecture/GPU/nvidia
tags:
  - CUDA
  - SIMT
  - Warp
  - GPU架構
  - HardwareImplementation
---

## 4.1 SIMT 架構

相關筆記：[[nvidia_gpu_SIMD_SIMT]] · [[CUDA_SIMT_執行模型與Coalesced_Memory_Access]] · [[Understanding_Hardware_Architecture]]

### SM（Streaming Multiprocessor）

- GPU 由多個 SM 組成
- 每個 SM 管理、排程、執行 32 個執行緒為一組的 **Warp**
- 一個 SM 同時維護多個 warp，透過快速上下文切換隱藏記憶體延遲

### Warp 執行

```
Block → 切分為若干 Warp（每個 32 threads）
Warp  → 由 Warp Scheduler 排程到執行單元（CUDA Core）
```

- 同一 warp 內所有 thread **共享同一 PC（Program Counter）**
- 若 warp 內 thread 走不同分支（Divergence），則序列執行各路徑，停用非當前路徑的 thread
- **Divergence 代價**：有效執行寬度下降，吞吐量降低

### SIMT vs SIMD

| 特性 | SIMT（CUDA） | SIMD（CPU AVX） |
|------|-------------|-----------------|
| 控制流 | 每個 thread 有獨立 PC | 整個向量共用 |
| 分支 | 支援（有 Divergence 代價） | 需手動 mask |
| 記憶體 | 每個 thread 可存取任意位址 | 通常連續 |
| 程式設計 | Scalar 寫法自動向量化 | 顯式 intrinsic |

---

## 4.2 Hardware Multithreading

SM 上同時駐留多個 warp，原因：

1. **隱藏記憶體延遲**：當前 warp 等待 global memory 時，立刻切換到就緒的 warp
2. **隱藏指令延遲**：ALU pipeline 有延遲（4~8 cycles），切換 warp 填充 pipeline

### 資源限制（Resource Partitioning）

每個 SM 的資源有限，決定能同時駐留多少 warp：

| 資源 | 說明 |
|------|------|
| Register File | 每個 thread 使用越多 register，可駐留 warp 越少 |
| Shared Memory | 每個 block 使用越多 shared memory，可駐留 block 越少 |
| Warp Slots | SM 最多支援的同時 warp 數（依 CC 不同） |
| Block Slots | SM 最多支援的同時 block 數 |

### Occupancy（佔用率）

```
Occupancy = 實際活躍 warp 數 / SM 最大 warp 數
```

- 高 occupancy ≠ 高效能（memory bound 時才顯著）
- 可用 **NVIDIA Occupancy Calculator** 或 Nsight 分析

相關筆記：[[Optimization_Techniques]] · [[Nsight_Compute_在_Linux_預設下需要開啟_GPU_硬體效能計數器的權限]]

---

## 4.3 記憶體存取模式

### Coalesced Access（合併存取）

同一 warp 的 32 個 thread 若存取連續對齊的 global memory，可合併為單一（或少數幾個）記憶體交易，大幅提升頻寬利用率。

```
✅ Coalesced：thread[i] 存取 array[i]           → 1 transaction
❌ Strided：  thread[i] 存取 array[i * stride]  → 32 transactions
❌ Random：   thread[i] 存取 array[rand()]       → 32 transactions
```

相關筆記：[[CUDA_SIMT_執行模型與Coalesced_Memory_Access]] · [[unlock_gpu_performance_global_memory_access_in_cuda]]

### Bank Conflict（Shared Memory）

Shared memory 分成 32 個 bank（每個 4 bytes）。同一 warp 若有多個 thread 存取同一 bank 的不同位址，會序列化存取（bank conflict）。

```
✅ 無衝突：  各 thread 存取不同 bank
✅ Broadcast：所有 thread 存取同一 bank 同一位址（廣播）
❌ 有衝突：  多個 thread 存取同一 bank 不同位址 → N-way conflict
```

相關筆記：[[Bank_Conflict_記憶庫衝突]]

---

## 4.4 執行緒區塊排程

- Block 一旦被指派到 SM 就不會移動
- 一個 SM 可同時執行多個 block（受資源限制）
- Block 之間無法直接通訊（需透過 global memory + 同步）
- **Cluster（CC 9.0）**：一組 block 保證排程到同一 GPC，可用 Distributed Shared Memory 互通

---

## 備註

- 各 CC 版本的 SM 資源規格見 [[CUDA-Programming-Guide-16-ComputeCapabilities]]
- Warp 層級的程式設計技巧見 [[CUDA-Programming-Guide-07-CppLanguageExtensions]]（Warp Shuffle / Vote 函式）
