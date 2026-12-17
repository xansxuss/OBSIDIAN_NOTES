---
title: TensorRT 10.5.0 Performance - 提升模型精度
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/accuracy-builder.html
author:
published:
created: 2026-11-20
description: TensorRT 模型精度問題診斷與改善方法：層輸出驗證、精度調控、Editable Timing Cache 戰術選擇。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/Performance
tags:
  - TensorRT
  - 模型精度
  - INT8
  - FP16
  - Polygraphy
  - 量化
---

# 提升模型精度

TensorRT 預設選擇效能最優的精度執行每一層（FP32/FP16/BF16/FP8/INT8），但有時會導致精度下降。

---

## 精度問題診斷與改善步驟

### 步驟 1：驗證層輸出

使用 **Polygraphy** 傾印層輸出，檢查 NaN 或 Inf：

```bash
# 檢查輸出中是否有 NaN/Inf
polygraphy run model.onnx --trt --validate

# 與 ONNX Runtime 比較輸出（golden value）
polygraphy run model.onnx --trt --onnxrt --compare
```

| 精度類型 | 常見精度問題 | 建議做法 |
|---------|-----------|---------|
| FP16 / BF16 | 中間層輸出溢位（overflow）或下溢（underflow） | 重新訓練模型使中間層輸出落在 FP16/BF16 範圍內 |
| INT8 | 量化誤差導致精度不足 | 更換代表性更好的 calibration 資料集 |
| INT8（PyTorch 模型） | PTQ 精度不足 | 嘗試 TensorRT [[ModelOptimizer]] 進行 QAT（Quantization-Aware Training），與 PTQ 比較後選精度較高者 |

### 步驟 2：調控層精度

若特定層因精度問題（層本身限制或模型特性）導致輸出錯誤，可手動指定：

- **層執行精度（execution precision）**：該層計算時使用的精度
- **層輸出精度（output precision）**：該層輸出 tensor 的精度

> 實驗性工具：**debug precision tool** 可自動找出需要用高精度執行的層（詳見 TRT 文件）。

### 步驟 3：使用 Editable Timing Cache 選擇戰術

若兩個針對相同模型建立的 Engine 精度不同，可能是某層選到了不良戰術：

1. 使用 Editable Timing Cache 傾印可用戰術清單
2. 手動更新 cache，指定使用正確的戰術

---

## 精度一致性預期

| 情境 | 預期行為 |
|------|---------|
| 相同 Engine 多次執行 | 輸出應**完全一致**（bit-accurate） |
| 相同模型不同 Engine build | 輸出可能略有差異（戰術選擇不同） |
| 相同 Engine 在不同 GPU 執行 | 不保證一致 |

> 若同一 Engine 多次執行結果不同（run-to-run variation），應回報 TensorRT Bug。

---

## 相關筆記

- [[TRT1050-PF-Ch01-Benchmarking]] — trtexec 量化測試指令
- [[TRT1050-PF-Ch07-BuilderPerformance]] — Builder 效能最佳化
- [[TRT1050-IL-Ch10-WorkingWithMixedPrecision]] — 混合精度詳細說明
