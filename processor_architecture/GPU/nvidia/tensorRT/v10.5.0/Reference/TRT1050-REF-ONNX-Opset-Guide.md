---
title: "TensorRT 10.5.0 — Reference：ONNX Opset 指南"
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/reference/onnx-opset-guide.html
author:
published:
created: 2026-11-20
description: TRT 10.5.0 ONNX parser 支援的 opset 版本、算子涵蓋範圍與匯出建議
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0
tags:
  - TensorRT
  - ONNX
  - opset
  - 算子支援
  - 模型匯出
  - 量化
---

## 概述

TensorRT 10.5.0 以 **ONNX interchange format** 作為從訓練框架匯入模型的主要管道，內建 ONNX parser library。Parser 向下相容至 **opset 9**，建議匯出時使用訓練框架支援的最新 opset 以獲得最廣算子覆蓋率。

> GitHub 上的 [ONNX-TensorRT](https://github.com/onnx/onnx-tensorrt) 專案可能支援比 TRT 內建 parser 更新的 opset，正式部署時以 TRT 版本文件為準。

---

## 支援的 ONNX 與 Opset 版本

| 項目 | TensorRT 10.5.0 |
|------|----------------|
| ONNX 套件版本 | 1.16.0 |
| 最低支援 opset（官方向下相容） | opset 9 以上 |
| 算子支援清單 | [ONNX-TensorRT operators.md（GitHub）](https://github.com/onnx/onnx-tensorrt/blob/main/docs/operators.md) |

---

## 量化與低精度類型的 Opset 里程碑

| Opset | 與 TensorRT 的關係 |
|-------|--------------------|
| 10 | 引入 `QuantizeLinear` / `DequantizeLinear`（Q/DQ） |
| 13 | 量化軸屬性（per-channel Q/DQ 必要）；PyTorch 1.8+ 匯出基準線 |
| 17 | `LayerNormalization` function op — 含有 LayerNorm 的網路建議使用 |
| 18 | `GroupNormalization` function op — 混合精度部署建議使用 |
| 19 | FP8 ONNX 類型（TRT 支援 E4M3FN）；opset 19 並非所有算子皆完整支援 |

> 含有 Normalization 層的網路若以混合精度部署，建議針對對應的 function op 使用最新 opset（例如 LayerNorm → opset 17，GroupNorm → opset 18）。

---

## TensorRT 10.5.0 新增 ONNX 算子支援

| 新增項目 | 說明 |
|---------|------|
| Real-valued STFT operators | 支援實數值短時傅立葉轉換（Short-Time Fourier Transform）ONNX 算子，擴充訊號處理能力 |

---

## 匯出建議

1. **從訓練框架匯出至支援的最新 opset**，再以 `trtexec --onnx=...` 或 ONNX parser API 驗證匯入。
2. 若 parser 回報不支援的算子，查詢 [operators.md](https://github.com/onnx/onnx-tensorrt/blob/main/docs/operators.md)，並以 [[ONNX GraphSurgeon]] 簡化計算圖。
3. 若目標 TRT 版本不支援模型使用的 opset，可用 **ONNX Model Opset Version Converter** 降版。

### 框架匯出參考

| 框架 | 推薦做法 |
|------|---------|
| **PyTorch** | 原生支援 `torch.onnx.export()`，PyTorch >= 2.0 建議搭配 opset 17+ |
| **TensorFlow** | 使用 [tf2onnx](https://github.com/onnx/tensorflow-onnx) 轉換 |
| **一般驗證** | `trtexec --onnx=model.onnx --verbose` |

---

## 常見匯入問題排查

- **不支援的算子**：查 operators.md → 嘗試 GraphSurgeon 替換或自訂 plugin（見 [[TRT1050-IL-Ch15-PluginsCpp]]）
- **opset 版本衝突**：使用 ONNX Opset Version Converter 降版至 TRT 支援範圍
- **Q/DQ 精度問題**：確認使用 opset 13+，並啟用 Explicit Quantization 模式（見 [[TRT1050-IL-Ch11-QuantizedTypes]]）

---

## 相關工具

| 工具 | 用途 |
|------|------|
| [[Polygraphy]] | 診斷 ONNX 匯入失敗、比較層輸出 |
| [[ONNX GraphSurgeon]] | 修改計算圖、替換不支援算子 |
| `trtexec` | 快速驗證 ONNX 模型可否被 TRT 解析 |
