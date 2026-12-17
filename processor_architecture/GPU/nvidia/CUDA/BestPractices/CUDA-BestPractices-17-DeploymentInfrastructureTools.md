---
title: CUDA C Best Practices Guide Ch17 - Deployment Infrastructure Tools
source: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-07
description: nvidia-smi GPU 監控工具、NVML 管理函式庫、叢集管理、JIT 快取環境變數與 CUDA_VISIBLE_DEVICES 裝置可見性控制
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - nvidia-smi
  - NVML
  - deployment
  - cluster-management
  - JIT
  - nvidia
---

# Ch17 - Deployment Infrastructure Tools

## 17.1 nvidia-smi

**NVIDIA System Management Interface (nvidia-smi)** 是命令列監控與管理工具，主要針對 Tesla 和特定 Quadro GPU。

- **輸出格式**：XML 或純文字，可輸出至 stdout 或檔案
- **注意**：新版本不保證向後相容舊版

### 17.1.1 可查詢狀態（Queryable state）

| 資訊類別 | 說明 |
|---------|------|
| **ECC 錯誤計數** | 單 bit 可修正錯誤 / 雙 bit 可偵測錯誤（本次開機 & 累計終身） |
| **GPU 使用率** | Compute 資源使用率 + 記憶體介面使用率 |
| **Active Compute Process** | 目前執行中的 Process 名稱/ID 與已分配 GPU 記憶體 |
| **時鐘與效能狀態** | 各時鐘域（SM, Mem, Video...）的最大/當前頻率，pstate |
| **溫度與風扇轉速** | GPU 核心溫度，主動散熱產品的風扇轉速 |
| **電源管理** | 當前板卡功耗 + 設定的功耗上限 |
| **識別資訊** | 序號、PCI 裝置 ID、VBIOS 版本、產品名稱 |

### 17.1.2 可修改狀態（Modifiable state）

| 設定項目 | 說明 |
|---------|------|
| **ECC 模式** | 啟用/停用 ECC 錯誤回報 |
| **ECC 重置** | 清除錯誤計數 |
| **Compute 模式** | 設定 GPU 是否允許運算，以及是獨佔還是共用 |
| **Persistence 模式** | 無應用連接時是否保持驅動載入（大多數情況建議啟用） |
| **GPU Reset** | 透過 secondary bus reset 重新初始化 GPU 硬體與軟體狀態 |

---

## 17.2 NVML（NVIDIA Management Library）

**NVML** 是 C-based API，提供與 nvidia-smi 相同的查詢與命令，設計為第三方系統管理應用程式的平台。

- **隨附方式**：CUDA Toolkit 8.0+ 內含；也可從 GPU Deployment Kit 單獨取得（單一標頭檔 + PDF 文件 + stub 函式庫 + 範例）
- **相容性**：每個新版 NVML 保持向後相容
- **語言 Binding**：Perl（via CPAN）、Python（via PyPI）
- 官方文件：https://developer.nvidia.com/nvidia-management-library-nvml

```python
# Python NVML 範例
import pynvml
pynvml.nvmlInit()
handle = pynvml.nvmlDeviceGetHandleByIndex(0)
info = pynvml.nvmlDeviceGetMemoryInfo(handle)
print(f"Total: {info.total}, Used: {info.used}, Free: {info.free}")
pynvml.nvmlShutdown()
```

---

## 17.3 叢集管理工具

許多主流 GPU 叢集管理工具透過 NVML 支援 CUDA GPU，包含資源排程、使用率監控與 GPU 感知調度等功能。

工具列表參見：https://developer.nvidia.com/cluster-management

---

## 17.4 編譯器 JIT 快取管理

執行時載入的 PTX device code 會由裝置驅動程式 **JIT（Just-in-Time）編譯**為二進位碼。

### JIT 的特點

| 特性 | 說明 |
|------|------|
| 增加載入時間 | 首次執行需 JIT 編譯 |
| 受益最新編譯器優化 | 每次更新驅動可自動使用更好的編譯結果 |
| 前向相容性 | 允許應用程式在編譯時不存在的 GPU 上執行 |

### JIT 快取位置控制

驅動程式預設將 JIT 結果快取至磁碟，可透過環境變數調整：

```bash
# 自訂快取路徑
export CUDA_CACHE_PATH=/tmp/my_cuda_cache

# 設定最大快取大小（bytes）
export CUDA_CACHE_MAXSIZE=268435456   # 256 MB
```

詳細說明參見 [[CUDA-BestPractices-15-CUDACompatibility]] 中的 PTX/JIT 說明，以及 CUDA C++ Programming Guide 的 "Just in Time Compilation" 章節。

---

## 17.5 CUDA_VISIBLE_DEVICES

透過環境變數 **`CUDA_VISIBLE_DEVICES`** 控制 CUDA 應用程式可見的 GPU 裝置，在應用程式啟動前設定。

### 使用方式

```bash
# 只使用系統 GPU 0 和 2（應用程式看到的裝置 ID 為 0 和 1）
export CUDA_VISIBLE_DEVICES=0,2
./my_cuda_app

# 只使用 GPU 1
CUDA_VISIBLE_DEVICES=1 ./my_cuda_app

# 使 CUDA 應用看不到任何 GPU（強制 CPU 路徑）
export CUDA_VISIBLE_DEVICES=""
```

### 重點說明

- 設定後，應用程式的裝置重新從 0 開始編號
  - 系統 GPU 0 → app 中的 device 0
  - 系統 GPU 2 → app 中的 device 1
- 適用情境：
  - 多 GPU 系統中指定特定 GPU 給特定 job
  - 叢集環境中的資源隔離（配合 SLURM 等排程器）
  - 測試時排除特定 GPU

---

## 重點整理

| 工具 | 主要用途 |
|------|---------|
| `nvidia-smi` | 命令列監控與管理，適合系統管理員 |
| `NVML` | C API，建置自訂監控/管理工具 |
| 叢集管理工具 | 規模化 GPU 資源調度（via NVML） |
| JIT 快取 | 環境變數控制快取路徑與大小，加速後續執行 |
| `CUDA_VISIBLE_DEVICES` | 控制 GPU 可見性，用於資源隔離與 job 分配 |
