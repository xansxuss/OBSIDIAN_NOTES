---
title: TRT1050 Architecture Ch02 - TensorRT's Capabilities
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/architecture/capabilities.html
author: NVIDIA Corporation
published: 
created: 2026-11-20
description: TensorRT 能力概覽：Build/Runtime 兩階段、Plugin、精度與型別、量化、動態形狀、DLA、Refit、Weight Streaming、trtexec、Polygraphy。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/Architecture
tags:
  - TensorRT
  - tensorRT
  - architecture
  - nvidia
  - GPU
  - v10-5-0
  - capabilities
  - quantization
  - DLA
  - plugins
---

# TRT 10.x.x Architecture Ch02 — TensorRT's Capabilities

- 官方文件：<https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/architecture/capabilities.html>
- 相關：[[TRT1050-AR-Ch01-ArchitectureOverview]]、[[TRT1050-AR-Ch03-HowTRTWorks]]

---

## C++ 與 Python API

- 兩者功能幾乎相同；C++ 效率較高、適合車用等合規要求場景
- Python API 並非所有平台都支援（如 QNX）

---

## 程式設計模型：兩階段

### Build Phase（建構階段）
最高層介面：**Builder**（[C++](https://docs.nvidia.com/deeplearning/tensorrt/api/c_api/classnvinfer1_1_1_i_builder.html) / [Python](https://docs.nvidia.com/deeplearning/tensorrt/api/python_api/infer/Core/Builder.html)）

建構流程：
1. 建立 **NetworkDefinition**（模型定義）
2. 設定 **BuilderConfig**（最佳化參數）
3. 呼叫 Builder 產生 **Engine**（序列化為 plan 檔案）

模型匯入方式：
- **ONNX parser**（最常見）：支援 TF、PyTorch 等多框架
- **Torch-TensorRT**：PyTorch 模型直接編譯（建議搭配 ModelOpt 量化）
- **TriPy**：Python API 逐層建構
- 手動 `add...` 方法逐層建構

> Builder 執行期間**不會深拷貝**權重，建構完成前不可釋放權重記憶體

### Runtime Phase（推論階段）
最高層介面：**Runtime**（[C++](https://docs.nvidia.com/deeplearning/tensorrt/api/c_api/classnvinfer1_1_1_i_runtime.html) / [Python](https://docs.nvidia.com/deeplearning/tensorrt/api/python_api/infer/Core/Runtime.html)）

推論流程：
1. 反序列化 plan → 建立 **Engine**
2. 從 Engine 建立 **ExecutionContext**
3. 重複執行：填入輸入 buffer → 呼叫 `enqueueV3()` → 等待完成

- 一個 Engine 可建立多個 ExecutionContext 並行執行
- 輸入/輸出 buffer 可位於 CPU 或 GPU 記憶體（依模型而定）

---

## Plugin

- TensorRT 透過 **Plugin 介面**支援原生不支援的運算
- ONNX parser 解析時可自動找到已註冊的 plugin
- 官方 plugin 函式庫：[GitHub: TensorRT plugin](https://github.com/NVIDIA/TensorRT/tree/main/plugin)
- 自訂 plugin 可與 engine 一起序列化
- cuDNN / cuBLAS 不再內建，需額外安裝；使用前須設定 `TacticSource` flag

---

## 支援的資料型別

| 型別 | 說明 |
|------|------|
| FP32 / FP16 / BF16 | 未量化浮點 |
| FP8 | 1-sign, 4-exp, 3-mantissa；需 Q/DQ 層轉換 |
| FP4 | 1-sign, 2-exp, 1-mantissa；需 Q/DQ 層；2元素打包為1 byte |
| INT8 | 低精度整數；隱式量化（需 scale）或顯式量化（需 Q/DQ）|
| INT4 | 僅用於 weight-only quantization；需 Q/DQ 層；2元素打包為1 byte |
| INT32 / INT64 | 整數計算 |
| UINT8 | 僅作為網路 I/O 型別；須透過 CastLayer 轉換 |
| BOOL | 布林型別 |
| E8M0 | 8-bit 純指數型別；僅用於 MXFP8 量化的 scale |

### 強型別 vs 弱型別（Strong Typing vs Weak Typing）
- **強型別**（推薦）：TensorRT 靜態推導中間 tensor 型別，嚴格遵守；TRT 10.12 起弱型別已棄用
- **弱型別**（預設，已棄用）：optimizer 可自動選擇較低精度以提升效能，預設 FP32
  - Model level：透過 `BuilderFlag` 控制（如全模型 FP16）
  - Layer level：逐層設定精度（針對數值敏感層保留高精度）

---

## 量化（Quantization）

- 支援 INT8、FP8、INT4、FP4 量化，大幅提升算力、降低記憶體與頻寬需求
- 需提供動態範圍（dynamic range）資訊：
  - **校正（Calibration）**：由 Builder 根據代表性輸入資料自動計算（目前限 INT8）
  - **QAT（Quantization-Aware Training）**：在框架中訓練後匯入，含 Q/DQ 資訊
- 詳見 [[TRT1050-IL-Ch12-WorkingWithQuantizedTypes]]

---

## Tensor 與資料格式

- TensorRT 內部假設多維陣列為 C-style（如 2D 卷積輸入最後三維為 CHW 格式）
- 最佳化過程中 TensorRT 內部會自動轉換格式（如 HWC 等），應用無法控制
- I/O boundary（網路輸入/輸出、Plugin 介面）暴露底層格式，以減少不必要的格式轉換
- Tensor 最多 2^31-1 個元素
- 詳見 [[TRT1050-IL-Ch08-IOFormats]]

---

## 動態形狀（Dynamic Shapes）

- 預設以定義時的輸入形狀最佳化；Builder 可設定讓執行時調整輸入維度
- 透過 **OptimizationProfile** 指定：最小形狀、最大形狀、最佳化點
- TensorRT 為每個 profile 建立最佳化 engine，執行時選擇對應 profile
- 詳見 [[TRT1050-IL-Ch14-WorkingWithDynamicShapes]]

---

## DLA（Deep Learning Accelerator）

- NVIDIA SoC 上的專用推論處理器，支援部分 TensorRT 層
- 可讓部分網路在 DLA 執行、其餘在 GPU 執行（逐層設定）
- 詳見 [[TRT1050-IL-Ch24-WorkingWithDLA]]

---

## Refitting（更新權重）

- 建構 engine 時可指定允許事後更新權重（不改變網路結構）
- 適用強化學習、保持結構重訓等場景
- 透過 **Refitter** 介面更新
- 詳見 [[TRT1050-IL-Ch06-RefittingEngines]]

---

## Weight Streaming（權重串流）

- 執行時將權重從 host 記憶體串流至 device，不在 engine 載入時全部複製
- 適合模型權重大於 GPU 可用記憶體的場景（但延遲增加明顯）
- 需在 Build（`BuilderFlag::kWEIGHT_STREAMING`）與 Runtime（`ICudaEngine::setWeightStreamingBudgetV2`）兩端啟用
- **僅支援強型別網路**
- 詳見 [[TRT1050-IL-Ch10-WeightStreaming]]

---

## trtexec

命令列工具，三大用途：
1. 基準測試網路（隨機資料或使用者提供）
2. 從模型（ONNX 等）產生序列化 engine
3. 從 Builder 產生序列化 timing cache

位於 TensorRT GitHub 的 `samples/trtexec/` 目錄。

---

## Polygraphy

Python + CLI 工具套件，主要功能：
- 在 TensorRT 與 ONNX Runtime 等多後端同時執行推論並比對結果
- 轉換模型（含 post-training quantization）
- 檢視模型資訊
- 修改 ONNX 模型（提取子圖、簡化、隔離錯誤 tactic）

---

## Multi-Device Inference（Preview）

- 跨多 GPU 擴展推論，支援更大模型、更高 batch 吞吐
- **DistCollective**：顯式分散式 collective op（AllReduce、AllGather 等），需 Ampere (SM80)+
- **Multi-device attention**：context parallelism 拆分 KV，需 Blackwell (SM100)+
- Preview 功能，詳見 [[TRT1050-IL-Ch11-TilingOptimization]]
