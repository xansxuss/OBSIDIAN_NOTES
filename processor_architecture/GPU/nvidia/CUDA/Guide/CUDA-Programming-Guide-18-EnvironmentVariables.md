---
title: "CUDA Programming Guide Ch18 - CUDA Environment Variables"
source: "https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/index.html#cuda-environment-variables"
author: ""
published: ""
created: 2026-11-07
description: "列出 CUDA 執行環境變數，涵蓋裝置列舉、JIT 編譯、執行控制與模組載入設定。"
categorization: "GPU/CUDA/系統設定"
tags:
  - CUDA
  - 環境變數
  - JIT
  - LazyLoading
  - CUDA_VISIBLE_DEVICES
---

## 概述

CUDA 提供多個環境變數，可在不修改程式的情況下控制執行行為。MPS 相關環境變數另見 GPU Deployment and Management guide。

---

## 裝置列舉與屬性

### `CUDA_VISIBLE_DEVICES`

| 值 | 說明 |
|----|------|
| 整數索引，逗號分隔 | 限制 CUDA 程式可見的 GPU |
| `GPU-<UUID>` | 以 UUID 指定裝置 |
| `MIG-GPU-<UUID>/<gi_id>/<ci_id>` | 指定 MIG 實例 |

**範例：**
```bash
# 只使用 GPU 1 和 GPU 2，順序為 2→1
export CUDA_VISIBLE_DEVICES=2,1

# 使用 UUID（可縮寫）
export CUDA_VISIBLE_DEVICES=GPU-8932f937

# 設定 -1 使所有裝置不可見（用於測試 no-GPU 路徑）
export CUDA_VISIBLE_DEVICES=-1
```

> 若序列中有無效索引，只有無效索引之前的裝置可見。

### `CUDA_MANAGED_FORCE_DEVICE_ALLOC`
- 值：`0`（預設）或 `1`
- 設為 1 時，強制所有 Managed Memory 分配至裝置記憶體。

### `CUDA_DEVICE_ORDER`
| 值 | 說明 |
|----|------|
| `FASTEST_FIRST`（預設）| 以效能快到慢排序 |
| `PCI_BUS_ID` | 以 PCI Bus ID 升冪排序 |

---

## JIT 編譯（Compilation）

| 環境變數 | 預設值 | 說明 |
|----------|--------|------|
| `CUDA_CACHE_DISABLE` | 0 | 設為 1 停用 JIT 二進位快取 |
| `CUDA_CACHE_PATH` | 平台預設路徑 | JIT 快取資料夾（Linux: `~/.nv/ComputeCache`） |
| `CUDA_CACHE_MAXSIZE` | 1 GiB（桌機）/ 256 MiB（嵌入式）| JIT 快取最大大小（bytes） |
| `CUDA_FORCE_PTX_JIT` | 0 | 設為 1 忽略內嵌二進位，強制 JIT 編譯 PTX |
| `CUDA_DISABLE_PTX_JIT` | 0 | 設為 1 停用 JIT，只用相容二進位 |
| `CUDA_FORCE_JIT` | 0 | 同 `CUDA_FORCE_PTX_JIT`，可被 `CUDA_FORCE_PTX_JIT=0` 覆寫 |
| `CUDA_DISABLE_JIT` | 0 | 同 `CUDA_DISABLE_PTX_JIT`，可被 `CUDA_DISABLE_PTX_JIT=0` 覆寫 |

> `CUDA_FORCE_PTX_JIT=1` 適合用來驗證程式包含有效的 PTX 嵌入碼，確保對未來架構的相容性。

---

## 執行控制（Execution）

| 環境變數 | 預設值 | 說明 |
|----------|--------|------|
| `CUDA_LAUNCH_BLOCKING` | 0 | 設為 1 使所有 kernel 啟動同步（偵錯用） |
| `CUDA_DEVICE_MAX_CONNECTIONS` | 8 | 設定 host 到裝置的 compute+copy engine 連線數（1-32，CC ≥ 3.5） |
| `CUDA_DEVICE_MAX_COPY_CONNECTIONS` | 8 | 設定 copy engine 連線數（1-32，CC ≥ 8.0） |
| `CUDA_AUTO_BOOST` | — | 覆寫 nvidia-smi 的 auto-boost 設定 |
| `CUDA_SCALE_LAUNCH_QUEUES` | — | 縮放啟動佇列大小（`"0.25x"`, `"0.5x"`, `"2x"`, `"4x"`） |

> 注意：當 `CUDA_DEVICE_MAX_CONNECTIONS` 和 `CUDA_DEVICE_MAX_COPY_CONNECTIONS` 同時設定時，只有 copy connections 數量會被 `CUDA_DEVICE_MAX_CONNECTIONS` 覆蓋。

---

## 除錯（cuda-gdb，Linux）

| 環境變數 | 說明 |
|----------|------|
| `CUDA_DEVICE_WAITS_ON_EXCEPTION` | 設為 1 時，裝置發生例外後程式暫停，允許附加除錯器 |

---

## MPS 服務（Linux）

| 環境變數 | 說明 |
|----------|------|
| `CUDA_DEVICE_DEFAULT_PERSISTING_L2_CACHE_PERCENTAGE_LIMIT` | 設定 L2 持久快取保留百分比（CC 8.x），需在啟動 MPS control daemon 前設定 |

---

## 模組載入（Module Loading）

| 環境變數 | 預設值 | 說明 |
|----------|--------|------|
| `CUDA_MODULE_LOADING` | `LAZY` | `EAGER`：立即載入所有 kernel；`LAZY`：延遲載入 |
| `CUDA_MODULE_DATA_LOADING` | `LAZY` | 控制資料（非 kernel）的載入模式，繼承自 `CUDA_MODULE_LOADING` |

詳細說明見 [[CUDA-Programming-Guide-20-LazyLoading]]。

---

## 函式庫預載入

| 環境變數 | 說明 |
|----------|------|
| `CUDA_FORCE_PRELOAD_LIBRARIES` | 設為 1 在驅動初始化時預載 NVVM 和 PTX JIT 函式庫（防止多執行緒死結） |

---

## 常用偵錯技巧

```bash
# 偵錯時強制同步執行，讓錯誤更容易定位
export CUDA_LAUNCH_BLOCKING=1

# 只使用特定 GPU
export CUDA_VISIBLE_DEVICES=0

# 強制 PTX JIT，測試前向相容性
export CUDA_FORCE_PTX_JIT=1

# 啟用 Lazy Loading 節省初始化時間
export CUDA_MODULE_LOADING=LAZY
```
