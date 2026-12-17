---
title: "CUDA C Best Practices Guide Ch03 - Application Profiling"
source: "https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-best-practices-guide/index.html#application-profiling"
author: ""
published: ""
created: 2026-11-07
description: "說明如何建立效能分析 profile、識別 hotspot，並透過 Amdahl's Law 與 Gustafson's Law 預估加速上限。"
categorization: "GPU/CUDA/最佳實踐"
tags:
  - CUDA
  - BestPractices
  - Profiling
  - AmdahlsLaw
  - 效能分析
---

## 3.1 Profile 分析流程

> ⭐ **高優先級**：先 profile 找 hotspot 再優化，不要盲目猜測瓶頸。

### 3.1.1 建立 Profile

**工具選擇：**

| 工具 | 平台 | 用途 |
|------|------|------|
| `gprof` | Linux | CPU hotspot 分析 |
| **Nsight Systems** | 全平台 | CPU+GPU timeline 分析 |
| **Nsight Compute** | 全平台 | GPU kernel 深度分析 |
| **NVIDIA Visual Profiler** | 舊版工具 | 已被 Nsight 系列取代 |

**使用 gprof 範例（找 CPU hotspot）：**
```bash
gcc -O2 -g -pg myprog.c    # -pg 啟用 profiling
./a.out
gprof ./a.out > profile.txt
```

輸出範例：
```
%time  cumulative  self  calls  name
33.34    0.02      0.02   7208  genTimeStep   ← 佔 1/3 時間！
16.67    0.03      0.01    240  calcStats
16.67    0.04      0.01      8  calcSummaryData
```

> **重要**：確保 profiling 使用的工作負載具代表性——非真實資料會導致錯誤的優化方向。

### 3.1.2 識別 Hotspot

從 profile 資料確定優化目標：
- `genTimeStep()` 佔 33% → **第一優先平行化目標**
- `calcStats()`, `calcSummaryData()` 各佔 17% → **下一輪 APOD 目標**

APOD 策略：每次聚焦一個 hotspot，小幅度、可驗證地迭代。

---

## 3.2 理解加速擴展性

### 3.1.3.1 強擴展（Strong Scaling）：Amdahl's Law

**固定問題規模**，增加處理器數，時間如何縮短：

$$S = \frac{1}{(1-P) + \frac{P}{N}}$$

- P = 可平行化的程式比例
- N = 處理器數量

**當 N → ∞ 時（GPU 有數千核心）：**
$$S_{max} = \frac{1}{1-P}$$

| 可平行化比例 P | 最大加速倍數 |
|-------------|------------|
| 50% | 2× |
| 75% | 4× |
| 90% | 10× |
| 95% | 20× |
| 99% | 100× |

> **結論**：P 決定加速上限。P < 50% 時，再多 GPU 也沒用；應先把序列瓶頸平行化。

### 3.1.3.2 弱擴展（Weak Scaling）：Gustafson's Law

**固定每個處理器的工作量**，增加處理器數，問題規模隨之成長：

$$S = N + (1-P)(1-N)$$

- 假設問題規模隨處理器數線性增長
- 更接近科學計算的真實情境（越大的網格 → 越高精度）

### 3.1.3.3 如何選擇

| 情境 | 適用法則 |
|------|---------|
| 問題規模固定（如分子模擬） | Amdahl's Law（強擴展） |
| 問題規模可增長（如 CFD 網格） | Gustafson's Law（弱擴展） |
| 一般應用 | 兩者混合 |

---

## 相關工具

- **Nsight Systems**：整體 CPU+GPU timeline，找系統級瓶頸
  ```bash
  nsys profile --trace=cuda,nvtx ./myapp
  nsys-ui report1.qdrep
  ```
- **Nsight Compute**：單一 kernel 的詳細指標（memory throughput、SM utilization）
  ```bash
  ncu --set full ./myapp
  ```

---

## 相關章節

- [[CUDA-BestPractices-01-Preface]]：APOD 設計循環
- [[CUDA-BestPractices-08-PerformanceMetrics]]：效能量測方法
- [[CUDA-BestPractices-09-MemoryOptimizations]]：記憶體優化
