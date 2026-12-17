---
title: "CUDA C Best Practices Guide Ch02 - Heterogeneous Computing"
source: "https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-best-practices-guide/index.html#heterogeneous-computing"
author: ""
published: ""
created: 2026-11-07
description: "說明 CPU-GPU 異質計算的本質差異：執行緒模型、記憶體架構，以及何種工作適合放到 GPU 執行。"
categorization: "GPU/CUDA/最佳實踐"
tags:
  - CUDA
  - BestPractices
  - 異質計算
  - GPU架構
  - CPU-GPU
---

## 2.1 Host（CPU）與 Device（GPU）的核心差異

| 特性 | CPU (Host) | GPU (Device) |
|------|-----------|-------------|
| **設計目標** | 最小化延遲（少數執行緒） | 最大化吞吐量（大量執行緒） |
| **執行緒數** | 數十至數百（context switch 昂貴） | 數萬至數十萬（輕量切換） |
| **執行緒切換** | 慢（需儲存/恢復暫存器） | 極快（各執行緒有獨立暫存器，無需切換） |
| **記憶體** | 獨立 RAM（系統記憶體） | 獨立 VRAM（裝置記憶體） |
| **最小平行單位** | 1 thread | 32 threads（warp） |
| **典型並發執行緒** | 64（2x32核 伺服器） | 160,000+（80 SM × 2048） |

> GPU 的核心理念：用「隱藏延遲」代替「降低延遲」——當一個 warp 在等待記憶體時，立即切換到另一個 warp 繼續運算。

---

## 2.2 什麼工作適合放到 GPU？

### 適合 GPU 的特徵

1. **大量資料平行操作**：同一操作套用在成千上萬個資料元素
2. **高 Arithmetic Intensity**：每次記憶體存取對應多次浮點運算
3. **規則的記憶體存取模式**：相鄰執行緒存取相鄰記憶體（coalescing）

### 判斷是否值得搬到 GPU

**關鍵比值：運算量 / 記憶體傳輸量（Arithmetic Intensity）**

```
矩陣加法（N×N）：
  - 運算：N² 次加法
  - 傳輸：3N² 個元素（A, B 輸入 + C 輸出）
  - Intensity = N²/3N² = O(1) → 傳輸成本高，收益有限

矩陣乘法（N×N）：
  - 運算：N³ 次 multiply-add
  - 傳輸：3N² 個元素
  - Intensity = N³/3N² = O(N) → N 越大，收益越高 ✅
```

### 資料管理原則

- **最小化傳輸次數**：資料一旦在 GPU 上，盡量讓它留在那裡
- **批次傳輸**：多個小傳輸合成一次大傳輸，分攤 overhead
- **即使某步驟在 CPU 更快**，若可避免往返傳輸，放在 GPU 執行仍可能整體更快

```
❌ 低效流程：
Host → GPU (kernel A) → Host → GPU (kernel B) → Host

✅ 高效流程：
Host → GPU (kernel A → kernel B) → Host
```

---

## 2.3 記憶體位置

- **Host Memory（系統 RAM）**：CPU 直接存取，PCIe 傳輸到 GPU
- **Device Memory（VRAM）**：GPU 高頻寬存取，CPU 透過 PCIe 存取（慢）
- **例外**：Jetson/Tegra 等 SoC 整合 GPU，host/device 記憶體實體上相同，但邏輯上仍是分開的

### 傳輸效能參考（典型值）

| 路徑 | 頻寬 |
|------|------|
| PCIe 4.0 ×16（Host ↔ GPU） | ~32 GB/s |
| GPU 內部 VRAM（L2 ↔ DRAM） | ~1,000 GB/s |

> 資料傳輸代價通常是 GPU 內部操作的 **30~100 倍**，優化時必須優先最小化傳輸。

---

## 2.4 記憶體存取 Coalescing

**Coalescing（合併存取）**：同一 warp 內的 32 個執行緒在同一時鐘週期存取連續的記憶體位址時，硬體可將其合併為少數幾次大型傳輸，大幅提升記憶體效率。

```cuda
// ✅ Coalesced：執行緒 i 存取 arr[i]（連續）
arr[threadIdx.x] = val;

// ❌ Non-coalesced：stride 存取（造成多次小型傳輸）
arr[threadIdx.x * stride] = val;
```

> 完全隨機存取雖然效率低，但 GPU（延遲隱藏）比 CPU（快取依賴）更能容忍它。

---

## 相關章節

- [[CUDA-BestPractices-09-MemoryOptimizations]]：記憶體優化詳解
- [[CUDA-BestPractices-08-PerformanceMetrics]]：頻寬量測方法
- [[CUDA-Programming-Guide-04-HardwareImplementation]]：SIMT、Warp 執行模型
