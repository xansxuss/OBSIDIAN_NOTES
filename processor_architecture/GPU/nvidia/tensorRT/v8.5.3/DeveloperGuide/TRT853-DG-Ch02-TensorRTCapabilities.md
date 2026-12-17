---
title: TensorRT 8.5.3 Developer Guide Ch02 - TensorRT's Capabilities
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-853/pdf/TensorRT-Developer-Guide.pdf
author: NVIDIA Corporation
published: 2024-04-01
created: 2026-12-12
description: TensorRT 8.5.3 Developer Guide第2章：Build/Runtime兩階段、Plugin、型別精度、量化、動態形狀、DLA、Refit、trtexec、Polygraphy總覽。
categorization: processor_architecture/GPU/nvidia/tensorRT/v8.5.3/DeveloperGuide
tags:
  - TensorRT
  - developer-guide
  - v8-5-3
  - nvidia
---

# Ch02 TensorRT's Capabilities

> 官方 PDF：`TensorRT-Developer-Guide.pdf`（PG-08540-001_v8.5.3）；章號與官方一致。

相關筆記：[[tensorRT]]、[[trtexec_help]]、[[TensorRT_reference]]

## 本章重點

TensorRT 的工作分兩階段：**Build（離線建置）**把模型最佳化成 engine；**Runtime（執行）**載入 engine 推論。本章為全貌導覽，細節見後續章節。

## 2.1 C++ 與 Python API

- 兩種語言功能幾乎相同；Python 可與 NumPy 等工具互通，C++ 效率較高、較易符合車用法規。
- 並非所有平台都有 Python API，請查 Support Matrix。

## 2.2 程式模型

### Build 階段

- 最上層介面是 `Builder`，負責最佳化模型並產出 engine。
- `NetworkDefinition` 定義模型：常見做法是匯出 ONNX 再用 parser 填入，也可用 `Layer`/`Tensor` 手工建構。
- `BuilderConfig` 指定最佳化方式：精度、記憶體/速度取捨、kernel 搜尋與快取。
- builder 會做：移除無用運算、常數摺疊、重排融合；可選降精度（FP16 或 INT8 量化）；對每層計時多種實作找出最低成本排程。
- 產出序列化的 **plan**，可立即還原或存檔。
- ⚠️ engine 預設綁定「TensorRT 版本」與「建置時 GPU」；network definition 不深拷貝權重，build 完成前不可釋放。

### Runtime 階段

- 最上層介面是 `Runtime`：還原 plan → engine → 建立 `ExecutionContext` → 反覆填 buffer、呼叫推論。
- `ExecutionContext` 保存一次呼叫的所有狀態；同一 engine 可建立多個 context 並行執行。
- `enqueueV2()` 只是把 kernel 排進 CUDA stream 就盡快回傳；要等完成需 `cudaStreamSynchronize`。

## 2.3 Plugin

- 用 `Plugin` 介面實作 TensorRT 原生不支援的運算，註冊到 `PluginRegistry` 後 ONNX parser 轉換網路時就能找到。
- TensorRT 8.5 推薦 `IPluginV2DynamicExt`（支援動態形狀）。
- 詳見 [[TRT853-DG-Ch09-ExtendingTensorRTWithCustomLayers]]。

## 2.4 型別與精度

| 型別 | 說明 |
|------|------|
| FP32 / FP16 | 未量化浮點型別 |
| INT8 | 低精度整數，需 scale（校正或手動設定動態範圍） |
| BOOL | 搭配支援的 layer 使用 |

- 預設可由 `BuilderFlag` 在模型層級允許較低精度（如一個旗標讓整模型用 FP16）；也可對單一敏感層指定精度。

## 2.5 量化

- 把浮點值線性壓縮捨入成 INT8，大幅提升吞吐量並降低記憶體頻寬需求。
- 取得動態範圍：builder 用代表性資料**校正（calibration，PTQ）**，或在框架做量化感知訓練（QAT）後匯入動態範圍資訊。
- 詳見 [[TRT853-DG-Ch07-WorkingWithINT8]]。

## 2.6 Tensor 與資料格式

- 多維 C 風格陣列代表 tensor；各 layer 對輸入有固定解讀（如 2D 卷積假設最後三維是 CHW）。
- 最佳化時內部會轉成更快格式，應用程式無法控制；但在 I/O 邊界會露出實際格式。

## 2.7 動態形狀

- 預設依定義時輸入形狀最佳化；也可設定成執行期調整。
- 加入一或多個 `OptimizationProfile`，指定每個輸入的 min/max/opt 形狀；TensorRT 為每個 profile 產生最佳化 engine。
- 詳見 [[TRT853-DG-Ch08-WorkingWithDynamicShapes]]。

## 2.8 DLA

- 許多 NVIDIA SoC 上的專用推論處理器，支援 TensorRT 部分 layer。
- 可讓部分網路跑 DLA、其餘跑 GPU，逐層指定裝置。
- 詳見 [[TRT853-DG-Ch12-WorkingWithDLA]]。

## 2.9 更新權重（Refit）

- 建 engine 時宣告權重之後可更新，適合結構不變但權重常更新的情境；用 `Refitter` 介面更新。需在 config 設定 `BuilderFlag::kREFIT`。

## 2.10 `trtexec` 工具

- 隨 `samples` 目錄提供的命令列工具：不寫程式就能做效能評測、由模型產生序列化 engine、產生 timing cache。
- 參數整理見 [[trtexec_help]]。

## 2.11 Polygraphy

- 協助在 TensorRT 與其他框架上執行、除錯深度學習模型的工具組（Python API + CLI）。
- 功能：跨後端比對推論結果、轉換模型格式（含 PTQ）、檢視模型資訊、命令列修改 ONNX 模型、找出有問題的 tactic。

## 相關筆記

- [[TRT853-DG-Ch01-Introduction]]
- [[TRT853-DG-Ch03-TheCppAPI]]
