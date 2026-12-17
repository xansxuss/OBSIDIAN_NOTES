---
title: TensorRT 10.5.0 Performance - 效能量測的硬體/軟體環境
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/hw-sw-environment.html
author:
published:
created: 2026-11-20
description: 影響 TensorRT 效能量測的硬體與軟體環境因素：GPU 時脈、功耗節流、散熱、PCIe 頻寬、同步模式等。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/Performance
tags:
  - TensorRT
  - 效能分析
  - GPU時脈
  - 功耗節流
  - PCIe
  - CUDA
---

# 效能量測的硬體/軟體環境

> 以下 `nvidia-smi` 相關操作**僅支援 dGPU 系統**，不適用 Mobile 平台（Jetson）。

---

## 影響因素總覽

| 分類 | 主要影響來源 |
|------|------------|
| 硬體環境 | GPU 時脈模式、功耗上限、散熱能力、PCIe 頻寬、NUMA 拓撲 |
| 軟體環境 | 驅動模式（TCC/WDDM）、同步機制（Blocking/SpinWait）、CUDA Graphs |

---

## 1. GPU 資訊查詢與監控

```bash
# 查詢 GPU 詳細資訊（產品名稱、功耗上限、時脈設定）
nvidia-smi -q

# 推論進行中並行監控（時脈頻率、功耗、溫度、使用率）
nvidia-smi dmon -s pcu -f <FILE> -c <COUNT>
```

---

## 2. GPU 時脈設定（Clock Locking）

| 模式 | 指令 | 特性 |
|------|------|------|
| 浮動時脈（預設） | `sudo nvidia-smi -rgc` | 閒置省電；有工作負載時 Boost；效能不穩定 |
| 鎖定特定頻率 | `sudo nvidia-smi -lgc <freq>` | 戰術選擇更確定；效能量測穩定但平均效能較低 |
| 查詢可用頻率 | `sudo nvidia-smi -q -d SUPPORTED_CLOCKS` | 列出支援的時脈值 |

**選擇建議：**
- 需要**可重現的效能數據** → 鎖定時脈
- 需要**最佳平均效能** → 浮動時脈（允許 Boost）
- 鎖定時脈後若發生節流，行為等同浮動時脈

---

## 3. 功耗節流（Power Throttling）

當平均 GPU 功耗達到功耗上限時，驅動強制降低時脈頻率。

```bash
# 設定功耗上限
sudo nvidia-smi -pl <power_cap>
```

**常見問題：**
- **短時間量測不穩定**：時脈頻率持續變化，20ms 內的量測會有較大誤差
- **基準測試推論間隙過大**：同步等待讓 GPU 閒置 → 功耗下降 → 節流較少 → 量測到的吞吐量虛高
- **輸入值影響功耗**：全 0 或 NaN 輸入比正常值省電（DRAM bit-flip 較少）→ 建議使用符合實際分布的輸入（`trtexec` 預設用隨機值，可用 `--loadInputs` 指定）

> `trtexec` 設計為最大化 GPU 利用率（幾乎無推論間隙），可量測真實吞吐量。

---

## 4. 散熱節流（Thermal Throttling）

GPU 溫度超過約 **85°C** 時觸發，驅動降低時脈防止過熱。

| GPU 散熱類型 | 節流原因與解法 |
|------------|--------------|
| 主動散熱（如 Quadro A8000） | 風扇損壞或氣流阻塞 |
| 被動散熱（如 NVIDIA A10） | 未安裝外部風扇/空調，氣流未流過 GPU |

> 高溫也會增加電路漏電流 → 相同時脈下功耗更高 → 功耗節流提早發生（即使尚未達到散熱節流閾值）。

---

## 5. H2D/D2H 資料傳輸與 PCIe 頻寬

### 最佳化建議

| 策略 | 說明 |
|------|------|
| 並行 H2D/D2H 與 GPU 計算 | 在獨立 stream 執行複製，以 CUDA event 同步 |
| Pinned Memory | `cudaHostAlloc()` / `cudaMallocHost()`；避免 Pageable memory 干擾 |
| 壓縮傳輸 | 高解析度影像改傳 JPEG 壓縮後在 GPU 解碼 |
| [[GPUDirect Storage]] | 從網路或檔案系統直接存取，繞過 host memory |

### NUMA 設定（AMD x86_64）

```bash
numactl --hardware   # 查看 NUMA 配置
```

- PCIe 頻寬跨 NUMA 節點比同節點**低得多**
- 建議：Host memory 分配在 GPU 所在的 NUMA 節點；H2D/D2H 的 CPU 執行緒也 pin 在同一節點

### trtexec 相關旗標

| 旗標 | 說明 |
|------|------|
| （預設） | 量測 H2D/D2H + GPU 合併延遲 |
| `--noDataTransfers` | 停用 H2D/D2H，僅量測 GPU 執行延遲 |

> Mobile 平台（Jetson）host/device 共享記憶體，使用 CUDA API 分配 Pinned memory 後不需 H2D/D2H。

---

## 6. TCC / WDDM 模式（Windows 專用）

| 模式 | 特性 |
|------|------|
| **TCC 模式** | 專注計算；停用 OpenGL/顯示；**推薦用於推論** |
| **WDDM 模式** | 支援顯示輸出；推論效能較差且不穩定 |

```bash
sudo nvidia-smi -dm [0|1]   # 0=WDDM, 1=TCC
```

> **不適用 Linux**。連接到顯示器的 GPU 不可設為 TCC。

---

## 7. Enqueue-Bound 工作負載與 CUDA Graphs

### 判斷方式

在 `trtexec` 輸出中，若 **Enqueue Time ≈ 或 > GPU Compute Time**，表示是 Enqueue-Bound。

### 成因

| 原因 | 說明 |
|------|------|
| 計算量太小 | 小 Conv/GEMM/Element-wise 運算；每個 CUDA kernel 啟動需 5~15 μs，kernel 本身執行時間更短 |
| 需要 device 同步的運算 | Loop、if-else 等條件運算 |

### 解法

| 方法 | 效果 |
|------|------|
| 增加 batch size | 提升每個 kernel 的計算量 |
| 啟用 CUDA Graph | `--useCudaGraph`；將 kernel 啟動打包成 graph，減少 Enqueue Time |

---

## 8. 同步模式：BlockingSync vs SpinWait

| 模式 | 機制 | CPU 資源 | 延遲穩定性 |
|------|------|---------|-----------|
| **BlockingSync**（預設） | Host thread 讓出 CPU 直到 device 完成 | 省 CPU；可執行其他工作 | 較不穩定（OS 排程變異） |
| **SpinWait** | Host thread 持續 polling | 消耗 CPU；功耗較高 | **更穩定**（適合精確量測） |

```bash
# trtexec 啟用 SpinWait（更穩定的延遲量測）
trtexec --useSpinWait ...
```

**CUDA API 對應：**
- `cudaStreamSynchronize()` → `cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync)` 切換為 BlockingSync
- `cudaEventSynchronize()` → event 建立時用 `cudaEventBlockingSync` flag

---

## 相關筆記

- [[TRT1050-PF-Ch01-Benchmarking]] — trtexec 基準測試指令參考
- [[TRT1050-PF-Ch02-MeasurementTechniques]] — 量測工具詳解
- [[TRT1050-PF-Ch04-Optimization]] — TensorRT 效能最佳化技術
