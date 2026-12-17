---
title: TensorRT 10.5.0 Quick Start Guide Ch07 - Additional Resources
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/quick-start-guide/index.html#resources
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: TensorRT 10.5.0 Quick Start Guide 第 7 章：額外資源與名詞解釋。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/QuickStartGuide
tags:
  - TensorRT
  - tensorRT
  - nvidia
  - GPU
  - inference
  - v10-5-0
  - quick-start-guide
---

# 7. Additional Resources

> 官方頁面：<https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/quick-start-guide/index.html#resources>（TensorRT 10.5.0，取自官方存檔）；章號與官方一致；官方 PDF `TensorRT-Quick-Start-Guide.pdf`（同資料夾）。本篇為繁體中文濃縮重點版，完整內容請見官方頁面。

相關筆記：[[tensorRT]]、[[trtexec_help]]

## 額外資源

| 資源 | 說明 |
|------|------|
| Layer builder API 文件（手動建構 engine，含 Python / C++ 的 Network Definition） | 需要最大彈性時使用：手動在 TensorRT 重建與訓練模型相同的網路，並載入模型權重 |
| ONNX-TensorRT（GitHub） | 簡單的高階 ONNX 轉換介面（含 Python runtime），適合早期用 ONNX 路徑做原型 |
| Torch-TensorRT（GitHub） | 把 TensorRT 帶進 PyTorch，一行程式碼即可把推論延遲降到 eager 執行的最多 1/5 |
| 效能分析工具 | TensorRT 整合 NVIDIA Nsight Systems 與 NVIDIA Deep Learning Profiler（DLProf），適合進一步最佳化與除錯準備上線的模型 |
| TensorRT 產品文件 | ONNX、layer builder、C++ 與舊版 API 的文件頁 |
| TensorRT OSS（GitHub） | 開源 TensorRT 元件、sample 與 plugin 範例 |
| TensorRT 開發者頁面 | 下載、文章與快速參考程式範例 |

## 7.1 名詞解釋（Glossary）

| 詞彙 | 說明 |
|------|------|
| Batch | 可一致處理的一組輸入；每個實例形狀相同、在網路中的流程相同，因此可並行計算 |
| Builder | TensorRT 的模型最佳化器：輸入網路定義，進行與裝置無關和與裝置相關的最佳化，產生 engine |
| Dynamic batch | 推論部署模式之一：batch size 到執行期才知道；TensorRT 6 起，engine 可讓輸入的所有維度在執行期調整（過去只有 batch 維度可調） |
| Engine | 經 TensorRT builder 最佳化的模型表示 |
| Explicit batch | 告知 builder 模型的輸入 tensor 含 batch 維度；implicit batch 模式（由使用者在執行期提供 batch size）已棄用，且 ONNX parser 不支援 |
| Framework integration | 把 TensorRT 整合進框架（如 TensorFlow），在框架內完成模型最佳化與推論 |
| Network definition | TensorRT 中模型的表示：tensor 與運算子組成的圖 |
| ONNX | Open Neural Network eXchange，與框架無關的機器學習模型表示標準 |
| ONNX parser | 由 ONNX 模型建立 TensorRT 網路定義的 parser |
| Plan | 序列化格式的最佳化推論 engine；一般應用建一次 engine，序列化成 plan 檔供之後使用，啟動時再還原 |
| Precision | 計算中表示數值的格式，於建構階段指定；支援 FP32、TF32、FP16、INT8 的混合精度推論；Ampere 之前的裝置預設 FP32，Ampere 及之後預設 TF32（以 FP32 儲存、較低精度運算的快速格式） |
| Runtime | 在 TensorRT engine 上執行推論的元件；支援同步 / 非同步執行、profiling、列舉與查詢 engine 輸入輸出 binding |
| TF-TRT | TensorFlow 與 TensorRT 的整合：最佳化並執行相容的子圖，其餘由 TensorFlow 執行 |

---
上一篇：[[TRT1050-QS-Ch06-UsingTheTensorRTRuntimeAPI]]｜索引：[[tensorRT/v10.5.0/QuickStartGuide/_index|索引]]｜下一篇：[[TRT1050-QS-Notices]]
