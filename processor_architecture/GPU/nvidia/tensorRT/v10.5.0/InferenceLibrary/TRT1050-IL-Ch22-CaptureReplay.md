---
title: TensorRT 10.5.0 – TensorRT API Capture and Replay
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/capture-replay.html
author: 
published: 
created: 2026-11-20
description: TensorRT API Capture & Replay 除錯工具：Capture Shim 攔截 API 呼叫並記錄為 JSON/BIN，Player 重播 Engine 建構流程，支援多網路與自訂環境變數控制。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/InferenceLibrary
tags:
  - TensorRT
  - debugging
  - capture-replay
  - engine-build
  - troubleshooting
  - nvidia
---

# TensorRT API Capture and Replay

此工具用於**記錄並重播** TensorRT Engine 建構過程，方便在不需要原始模型或應用程式的情況下重現問題。

---

## 核心元件

| 元件 | 說明 |
|------|------|
| **Capture Shim**（`libtensorrt_shim.so`）| 攔截所有 TensorRT API 呼叫，儲存為 `.json`（API 呼叫）+ `.bin`（常數/權重）|
| **Player**（`tensorrt_player`）| 讀取 JSON/BIN，重播 Engine 建構步驟 |

> ⚠️ 目前僅支援 **Linux**（x86_64 和 AArch64）。

---

## 使用方式

### 方式一：LD_PRELOAD（推薦，適用大多數情形）

```bash
export TRT_SHIM_OUTPUT_JSON_FILE=capture.json
LD_PRELOAD=libtensorrt_shim.so ./your-app
```

### 方式二：Drop-in Replacement（適用 trtexec 或動態載入 TRT 的應用）

```bash
# 備份原始函式庫，以 Shim 取代
mv <trt_lib_path>/libnvinfer.so.<major> libnvinfer_orig.so.<major>
cp libtensorrt_shim.so <trt_lib_path>/libnvinfer.so.<major>

# 執行時指向原始函式庫
TRT_SHIM_OUTPUT_JSON_FILE=capture.json \
TRT_SHIM_NVINFER_LIB_NAME=<path>/libnvinfer_orig.so.<major> \
./your-app
```

### 重播 Engine

```bash
tensorrt_player -j capture.json -o output.engine

# 有自訂 Plugin 時需預載 Plugin 庫
LD_PRELOAD=libmy_plugin.so tensorrt_player -j capture.json -o output.engine
```

---

## 多網路支援

同一個 Process 中建構多個 Network 時，Player 會為每個網路各產生一個 Engine 檔案：

```
output.engine0  ← 第一個網路
output.engine1  ← 第二個網路
...
```

**每個 Network 的物件（tensor、layer 等）獨立追蹤，同一權重指標在不同 Network 間不衝突。**

---

## 環境變數（選用）

| 環境變數 | 說明 | 預設值 |
|---------|------|--------|
| `TRT_SHIM_OUTPUT_JSON_FILE` | JSON 輸出路徑（BIN 存於同目錄）| `capture.json` |
| `TRT_SHIM_NVINFER_LIB_NAME` | 被攔截的 TRT 函式庫路徑 | `libnvinfer.so` |
| `TRT_SHIM_DUMP_API` | 印出每個 API 呼叫的進入/離開訊息 | `false` |
| `TRT_SHIM_PRINT_WELCOME` | 啟動時印歡迎訊息 | `false` |
| `TRT_SHIM_FORCE_SINGLE_THREAD_API` | 強制單執行緒 API（debug 用，設定 JSON 路徑後忽略）| `false` |
| `TRT_SHIM_INLINE_WEIGHTS_LOWER_EQUAL_THAN` | 元素數 ≤ 此值的權重直接 inline 到 JSON | `8` |
| `TRT_SHIM_MARK_AS_RANDOM_WEIGHTS_GREATER_EQUAL_THAN` | 元素數 ≥ 此值的權重標記為 random（不儲存）| Max int |
| `TRT_SHIM_FLUSH_AFTER_EVERY_CALL` | 每次 API 呼叫後立即 flush | `false` |
| `TRT_SHIM_FLUSH_ON_BUILD` | 每次 buildSerializedNetwork 後 flush | `false` |
| `TRT_SHIM_SET_TACTIC_CACHE` | 指定 Tactic Cache 路徑，確保 tactic 選擇一致 | `""` |

---

## Flush 時機

| 條件 | 行為 |
|------|------|
| Process 結束 | 自動 flush |
| `TRT_SHIM_FLUSH_AFTER_EVERY_CALL=true` | 每次 API 呼叫後 flush |
| `TRT_SHIM_FLUSH_ON_BUILD=true` | 每次 buildSerializedNetwork 後 flush |

> 每次 flush 時 `.json` 被覆寫，`.bin` 為追加模式。

---

## 已知限制

- 自訂 Plugin 僅限：
  - **PluginV2**（靜態注冊，`REGISTER_TENSORRT_PLUGIN`）
  - 動態注冊（`registerCreator()`）**不支援**
  - Python Plugin **不支援**
  - Plugin 必須外部提供，不可序列化進 Engine（`config->setPluginsToSerialize` 不支援）
- `trtexec --saveEngine` 不支援
- `buildSerializedNetworkToStream` 和 `buildSerializedNetworkWithKernelText` 不被捕獲

---

## 相關參考

- [[TRT1050-IL-Ch01-BuildingTRTEngine]] — Engine 建構流程
- [[TRT1050-IL-Ch17-PluginsAdvanced]] — Plugin Timing Cache
