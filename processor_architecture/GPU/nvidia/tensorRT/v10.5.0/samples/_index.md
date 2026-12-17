---
title: TensorRT 10.5.0 samples 範例總覽
source: /opt/nvidia/TensorRT/samples/
author: NVIDIA
published:
created: 2026-12-11
description: TensorRT 10.5.0 官方C++ samples目錄11篇範例索引，涵蓋建構器/外掛/動態形狀/精度控制/命令列工具等主題
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/samples
tags:
  - TensorRT
  - tensorrt-10.5.0
  - index
---

# TensorRT 10.5.0 samples 總覽（11篇）

`/opt/nvidia/TensorRT/samples/` 下 11 個 C++ 範例目錄（不含 `python/` 子目錄範例）的完整索引。

## 一、總表

| 編號 | 範例 | 核心主題 |
|---|---|---|
| 01 | [[TRT1050-SMP-01-AlgorithmSelector]] | `IAlgorithmSelector` 決定性建構、演算法快取讀寫 |
| 02 | [[TRT1050-SMP-02-CharRNN]] | `ILoop`/`IRecurrenceLayer` 手刻 LSTM |
| 03 | [[TRT1050-SMP-03-DynamicReshape]] | `IOptimizationProfile` 動態形狀、INT8 校正設定檔 |
| 04 | [[TRT1050-SMP-04-INT8API]] | 手動逐張量 `setDynamicRange()`、無校正器 INT8 |
| 05 | [[TRT1050-SMP-05-IOFormats]] | `setAllowedFormats()` 張量記憶體佈局（kLINEAR/kCHW2/kCHW4/kCHW32/kHWC8） |
| 06 | [[TRT1050-SMP-06-NamedDimensions]] | ONNX 具名維度參數、多輸入動態維度相等約束 |
| 07 | [[TRT1050-SMP-07-NonZeroPlugin]] | `IPluginV3` 三介面、size tensor 資料相依輸出形狀 |
| 08 | [[TRT1050-SMP-08-OnnxMNIST]] | 官方 Hello World、ONNX 解析標準骨架、Softmax 後處理 |
| 09 | [[TRT1050-SMP-09-OnnxMnistCoordConvAC]] | `initLibNvInferPlugins()` 載入官方內建外掛、CoordConv 層 |
| 10 | [[TRT1050-SMP-10-ProgressMonitor]] | `IProgressMonitor` 巢狀進度回報、終端機逸出序列繪圖 |
| 11 | [[TRT1050-SMP-11-Trtexec]] | 命令列工具、動態函式庫載入（full/lean/dispatch）、效能剖析 |

## 二、主題分組

- **建構器進階控制**：01（演算法選擇）、04/05（精度與格式）、10（進度監控）、11（強型別網路）。
- **動態/資料相依形狀**：03（一般動態形狀）、06（具名維度約束）、07（size tensor 資料相依形狀）。
- **自訂外掛（Plugin）**：07（自行實作 `IPluginV3`）、09（使用官方內建外掛）、11（`--plugins` 動態載入外掛函式庫）。
- **ONNX 基礎工作流程**：08（標準骨架）、09（含自訂層的 ONNX 模型）、06（具名維度 ONNX 特性）。
- **手刻網路層**：02（LSTM，不依賴 ONNX 解析，手動用 Layer API 組裝網路）。
- **命令列/工具**：11（trtexec，唯一不需寫程式碼即可使用的工具）。

## 三、觀察重點

1. 幾乎所有範例共用同一套建構骨架（`Builder`→`NetworkDefinition`→`BuilderConfig`→`Parser`→`buildSerializedNetwork`→`deserializeCudaEngine`），差異集中在 `constructNetwork()` 內部對 `config`/`network` 的進階設定——這套骨架完整說明見 [[TRT1050-SMP-08-OnnxMNIST]]。
2. `IPluginV3` 系列介面（07）是 TensorRT 10.x 相對舊版最重要的外掛機制升級，支援資料相依輸出形狀，是舊版 `IPluginV2` 無法做到的。
3. INT8 精度設定有兩種互補的 API 層級：全域統一範圍（`setAllDynamicRanges()`，見 08/09）與逐張量精細控制（`ITensor::setDynamicRange()`，見 [[TRT1050-SMP-04-INT8API]]）。
4. `trtexec`（11）是日常開發與效能測試的主要入口工具，其命令列選項與其餘 10 篇範例中程式碼層級的 API 呼叫有大量對應關係（`--int8`↔`setFlag(kINT8)`、`--useDLACore`↔`enableDLA()`、`--plugins`↔`IPluginV3`/`IPluginV2` 外掛註冊）。

## 相關筆記

- TensorRT 10.5.0 官方文件筆記見同一版本目錄下的文件系列（非 samples）。
