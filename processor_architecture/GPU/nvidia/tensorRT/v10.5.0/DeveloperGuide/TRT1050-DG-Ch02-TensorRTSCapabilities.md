---
title: TensorRT 10.5.0 Developer Guide Ch02 - TensorRT’s Capabilities
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/developer-guide/index.html#fit
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: TensorRT 10.5.0 Developer Guide 第 2 章：Build 與 Runtime 兩階段、plugin、型別與精度、量化、動態形狀、DLA、Refit、trtexec。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/DeveloperGuide
tags:
  - TensorRT
  - tensorRT
  - nvidia
  - GPU
  - inference
  - v10-5-0
  - developer-guide
---

# 2. TensorRT’s Capabilities

> 官方頁面：<https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/developer-guide/index.html#fit>（TensorRT 10.5.0，取自官方存檔）；章號與官方一致；官方 PDF `TensorRT-Developer-Guide.pdf` 未能取得（官方站已移除舊版，Wayback 無完整存檔），故此資料夾無 PDF。本篇為繁體中文濃縮重點版，完整內容請見官方頁面。

相關筆記：[[tensorRT]]、[[trtexec_help]]、[[TensorRT_reference]]

## 本章重點

TensorRT 的工作分成兩個階段：**Build（建置，通常離線）** 把模型最佳化成 engine；**Runtime（執行）** 載入 engine 做推論。本章是全貌導覽，細節在後續章節。

## 2.1 C++ 與 Python API

- 兩種語言的功能幾乎相同；Python 可與 NumPy、SciPy 等工具互通，C++ 效率較高，也較容易符合車用等法規要求。
- 並非所有平台都有 Python API，請查 Support Matrix。

## 2.2 程式模型

### 2.2.1 Build 階段

- 最上層介面是 `Builder`，負責最佳化模型並產出 `Engine`。
- 流程：建立 network definition → 設定 builder 設定 → 呼叫 builder 建出 engine。

| 介面 | 用途 |
|------|------|
| `NetworkDefinition` | 定義模型。最常見做法是匯出 ONNX，再用 ONNX parser 填入；也可用 `Layer`、`Tensor` 逐步手工建構 |
| `BuilderConfig` | 指定最佳化方式：降低運算精度、記憶體與速度的取捨、限制可選的 CUDA kernel、kernel 搜尋與快取 |

- 必須指定輸入與輸出 tensor 並命名，執行時才能把 buffer 綁定上去；沒標為輸出的 tensor 視為暫存值，可能被最佳化掉。
- builder 會做：移除無用運算、常數摺疊、重排與融合運算；可選擇降精度（FP16 或量化成 INT8）；並對每個 layer 計時多種實作與資料格式，找出總成本最低的排程。
- 產出的 engine 是序列化的 **plan**，可立即還原，也可存檔備用。

注意事項：

- engine 預設綁定「TensorRT 版本」與「建置時的 GPU」；要向前相容請看 Version Compatibility 與 Hardware Compatibility。
- network definition 不會深拷貝權重陣列（例如卷積權重），build 完成前不可釋放；用 ONNX parser 匯入時，parser 擁有權重，同樣不可先銷毀。
- builder 會計時挑選演算法，若同時有其他 GPU 工作在跑，會干擾計時、導致最佳化結果變差。

### 2.2.2 Runtime 階段

- 最上層介面是 `Runtime`。典型步驟：還原 plan 得到 engine → 由 engine 建立 execution context → 反覆「填入輸入 buffer → 呼叫 `enqueueV3()`」。
- `Engine` 代表最佳化後的模型，可查詢輸入輸出 tensor 的維度、資料型別、格式。
- `ExecutionContext` 是呼叫推論的主要介面，保存一次呼叫的所有狀態；同一個 engine 可建立多個 context 並行執行。
- 輸入輸出 buffer 可能在 CPU 或 GPU 記憶體，不確定時可向 engine 查詢。
- `enqueueV3` 只是把 kernel 排進 CUDA stream 就盡快回傳；有些網路需要在 CPU 與 GPU 間多次交接，可能不會馬上返回。要等完成請對 stream 呼叫 `cudaStreamSynchronize`。

## 2.3 Plugin

- 可用 `Plugin` 介面自行實作 TensorRT 原生不支援的運算；註冊到 `PluginRegistry` 後，ONNX parser 轉換網路時就能找到。
- TensorRT 內建一批 plugin，也可自寫 plugin 函式庫並與 engine 一起序列化。
- TensorRT 不再隨附也不再依賴 cuDNN、cuBLAS；若需要，要自行安裝，並用 `IBuilderConfig::setTacticSource()` 設定對應的 `TacticSource` 旗標才能取得 `cudnnContext*` / `cublasContext*`。
- 詳見 [[TRT1050-DG-Ch10-ExtendingTensorRTWithCustomLayers]]。

## 2.4 型別與精度

### 2.4.1 支援的型別

TensorRT 支援 FP32、FP16、BF16、FP8、INT4、INT8、INT32、INT64、UINT8、BOOL。

| 型別 | 說明 |
|------|------|
| FP32 / FP16 / BF16 | 未量化的浮點型別 |
| INT8 | 低精度整數。隱式量化：視為量化整數，tensor 必須有 scale（校正或 `setDynamicRange`）；顯式量化：視為有號整數，轉換需明確的 Q/DQ layer |
| INT4 | 僅用於權重壓縮（weight-only quantization），計算前須反量化；轉換需 Q/DQ layer；序列化時每個 byte 打包 2 個元素 |
| FP8 | 8 位元浮點（1 位元符號、4 位元指數、3 位元尾數）；轉換需 Q/DQ layer |
| UINT8 | 只能當網路 I/O 型別：輸入須先用 `CastLayer` 轉成 FP32 或 FP16；輸出須由明確插入的 `CastLayer` 產生（僅支援由 FP32 / FP16 轉入）；不支援 UINT8 量化；`ConstantLayer` 不支援輸出 UINT8 |
| BOOL | 搭配支援的 layer 使用 |

### 2.4.2 強型別與弱型別

- 預設為**弱型別（weakly typed）**：TensorRT 若能提升效能，可自行替換 tensor 的精度，浮點運算預設用 FP32。有兩種方式指定精度：
  - 模型層級：用 `BuilderFlag` 允許選用較低精度（例如一個旗標就讓整個模型用 FP16）；對輸入動態範圍約為 1 的正規化模型，通常能大幅加速且精度幾乎不變。
  - 單一 layer：當某層對數值敏感或需要大動態範圍時，可指定該層的運算精度。
- **強型別（strongly typed）**：optimizer 依輸入型別與運算子規格靜態推導各 tensor 的型別，並嚴格遵守，與框架的型別推導語意一致。

## 2.5 量化

- 支援把浮點值線性壓縮並捨入成 INT8、FP8、INT4，可大幅提升運算吞吐量，同時降低儲存與記憶體頻寬需求。
- 量化時必須知道 tensor 的動態範圍，範圍外的值會被截斷。
- 取得動態範圍的方式：builder 用代表性輸入資料**校正（calibration）**（目前僅支援 INT8）；或在框架做量化感知訓練（QAT）後，連同動態範圍資訊匯入。
- 詳見 [[TRT1050-DG-Ch07-WorkingWithQuantizedTypes]]。

## 2.6 Tensor 與資料格式

- 建網路時，多維 C 風格陣列代表 tensor；各 layer 對輸入有固定解讀，例如 2D 卷積假設最後三維是 CHW，沒有 WHC 之類的選項。
- tensor 元素數上限為 2^31-1。
- 最佳化時 TensorRT 內部會轉成更快的格式（含 HWC 及更複雜的格式），應用程式無法控制；但在 I/O 邊界（網路輸入輸出、與 plugin 交換資料）會露出實際格式，讓應用程式減少不必要的轉換。

## 2.7 動態形狀

- 預設依定義時的輸入形狀（batch、影像大小等）最佳化；也可設定成執行時調整。
- 在 builder 設定中加入一或多個 `OptimizationProfile`，指定每個輸入的最小、最大形狀與一個最佳化點；TensorRT 會為每個 profile 產生最佳化的 engine，執行時再選用 profile。
- 詳見 [[TRT1050-DG-Ch09-WorkingWithDynamicShapes]]。

## 2.8 DLA

- DLA（Deep Learning Accelerator）是許多 NVIDIA SoC 上的專用推論處理器，支援 TensorRT 部分 layer。
- 可讓部分網路跑在 DLA、其餘跑在 GPU；兩邊都能跑的 layer，可在 builder 設定中逐層指定裝置。
- 詳見 [[TRT1050-DG-Ch13-WorkingWithDLA]]。

## 2.9 更新權重（Refit）

- 建 engine 時可宣告權重之後可更新，適合結構不變、權重常更新的情境（如強化學習或重新訓練）；用 `Refitter` 介面更新。

## 2.10 串流權重（Weight Streaming）

- 執行時把權重從主機記憶體串流到裝置記憶體，而不是載入 engine 時就全放在 GPU 記憶體；可跑權重大於可用 GPU 記憶體的模型，但延遲可能大增。
- 建置時需 `BuilderFlag::kWEIGHT_STREAMING`，執行時用 `ICudaEngine::setWeightStreamingBudgetV2`；**只支援強型別網路**。

## 2.11 `trtexec` 工具

- 隨 `samples` 目錄提供的命令列工具，不用寫程式就能使用 TensorRT，三個主要用途：
  1. 以隨機或指定輸入資料對網路做效能評測（benchmark）。
  2. 由模型產生序列化 engine。
  3. 由 builder 產生序列化的 timing cache。
- 參數整理請見 [[trtexec_help]]。

## 2.12 Polygraphy

- Polygraphy 是協助在 TensorRT 與其他框架上執行、除錯深度學習模型的工具組，包含 Python API 與命令列介面（CLI）。
- 主要功能：
  - 在多個後端（如 TensorRT、ONNX-Runtime）上執行推論並比對結果。
  - 轉換模型格式，例如轉成帶訓練後量化（PTQ）的 TensorRT engine。
  - 檢視各種模型的資訊。
  - 在命令列修改 ONNX 模型：擷取子圖、簡化與清理。
  - 找出 TensorRT 中有問題的 tactic。

---
上一篇：[[TRT1050-DG-Ch01-Introduction]]｜索引：[[tensorRT/v10.5.0/DeveloperGuide/_index|索引]]｜下一篇：[[TRT1050-DG-Ch03-TheCppAPI]]
