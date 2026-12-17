---
title: "CUDA C Best Practices Guide Ch08 - Performance Metrics"
source: "https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-best-practices-guide/index.html#performance-metrics"
author: ""
published: ""
created: 2026-11-07
description: "CUDA 效能測量方法：CPU/GPU 計時器、理論頻寬計算、有效頻寬計算與 Profiler 指標解讀。"
categorization: "GPU/CUDA/效能分析"
tags:
  - CUDA
  - BestPractices
  - 效能分析
  - 頻寬
  - Profiling
---

## 章節概覽

效能測量是優化的基礎，需正確理解**頻寬**（Bandwidth）在效能中的核心地位。

---

## 8.1 計時（Timing）

### 8.1.1 CPU 計時器注意事項

**關鍵問題**：大多數 CUDA API 呼叫是**非同步**的，包括：
- 所有 Kernel 啟動
- 名稱含 `Async` 後綴的記憶體複製函式

**正確做法**：在 CPU 計時前後加 `cudaDeviceSynchronize()`

```c
// 正確：在計時範圍前後同步
cudaDeviceSynchronize();  // 開始計時前確保 GPU 閒置
// [開始 CPU 計時]
kernel<<<grid, threads>>>(args);
cudaDeviceSynchronize();  // 等待 kernel 完成
// [停止 CPU 計時]
```

**不適合用於跨 Stream 計時**：
- `cudaStreamSynchronize()` 只同步指定 stream
- `cudaEventSynchronize()` 只等待特定 stream 的事件
- 其他 stream 的作業可能被計入，造成測量誤差

> ⚠️ 同步點會造成 GPU 管線停頓（Pipeline Stall），應盡量減少使用。

---

### 8.1.2 CUDA GPU 計時器（Event API）

CUDA Event API 在 **GPU 時鐘**上計時，精度約 **~0.5 microsecond**，與作業系統無關。

**完整範例**：

```c
cudaEvent_t start, stop;
float time;

cudaEventCreate(&start);
cudaEventCreate(&stop);

cudaEventRecord(start, 0);           // 在 stream 0 插入開始事件
kernel<<<grid, threads>>>(args);
cudaEventRecord(stop, 0);            // 在 stream 0 插入結束事件
cudaEventSynchronize(stop);          // 等待 stop 事件完成

cudaEventElapsedTime(&time, start, stop);  // 回傳毫秒（ms）

cudaEventDestroy(start);
cudaEventDestroy(stop);
```

**重要**：`cudaEventElapsedTime()` 回傳值單位為**毫秒（ms）**。

---

## 8.2 頻寬（Bandwidth）

> 🔴 **High Priority**：以有效頻寬（Effective Bandwidth）作為效能與優化的衡量指標。

頻寬是 GPU 效能最關鍵的限制因素，幾乎所有程式碼變更都應評估對頻寬的影響。

### 8.2.1 理論頻寬計算

**公式**：
```
理論頻寬（GB/s） = (時脈MHz × 1e6 × 匯流排寬度bytes × DDR係數) / 1e9
```

**Tesla V100 範例**：
- 記憶體時脈：877 MHz
- 記憶體介面：4096-bit（= 512 bytes）
- HBM2（雙倍資料率，DDR 係數 = 2）

```
(877 × 10^6 × (4096/8) × 2) / 10^9 = 898 GB/s
```

**ECC 影響**：
| 記憶體類型 | ECC 開啟影響 |
|-----------|------------|
| GDDR（ECC enabled）| 可用 DRAM 減少 6.25%，有效頻寬約降低 20% |
| HBM2 | 有專用 ECC 資源，幾乎無額外開銷 |

---

### 8.2.2 有效頻寬計算

**公式**：
```
有效頻寬（GB/s） = ((Br + Bw) / 10^9) / time(秒)
```

- `Br`：每次 Kernel 執行讀取的位元組數
- `Bw`：每次 Kernel 執行寫入的位元組數

**矩陣複製範例**（2048×2048 float matrix）：
```
有效頻寬 = ((2048² × 4 × 2) / 10^9) / time
         = ((4096 × 4096 × 4 × 2) / 10^9) / time
```
- 乘以 `× 4`：每個 float 4 bytes
- 乘以 `× 2`：一次讀 + 一次寫

> ⚠️ 計算理論頻寬與有效頻寬時，必須使用**相同的除數**（`10^9` 或 `1024^3`），才能有效比較。

---

### 8.2.3 Profiler 中的吞吐量指標

Nsight / Visual Profiler 提供多項記憶體吞吐量指標：

| 指標 | 意義 |
|------|------|
| **Requested Global Load/Store Throughput** | Kernel 實際請求的全域記憶體吞吐量，等同有效頻寬計算結果 |
| **Global Load/Store Throughput** | 實際傳輸的全域記憶體吞吐量（含對齊填充的浪費） |
| **DRAM Read/Write Throughput** | 實際 DRAM 層級吞吐量 |
| **Global Memory Load/Store Efficiency** | Requested / Actual，反映 Coalescing 效率 |

**兩個數字都很重要**：
- **Actual Throughput** → 距硬體上限的差距（代表 compute bound 或 memory bound 程度）
- **Requested vs Actual 比值（Efficiency）** → 反映 Global Memory Coalescing 品質

> 若 Efficiency 低，表示有大量未對齊存取（非 Coalesced），應優先改善存取模式。
> 詳見 [[CUDA-BestPractices-09-MemoryOptimizations]]

---

## 相關章節

- [[CUDA-BestPractices-09-MemoryOptimizations]]：記憶體存取 Coalescing 與頻寬最佳化
- [[CUDA-BestPractices-10-ExecutionConfigurationOptimizations]]：提升 GPU 佔用率
