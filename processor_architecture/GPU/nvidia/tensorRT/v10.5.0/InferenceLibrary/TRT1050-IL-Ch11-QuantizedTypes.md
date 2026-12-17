---
title: TensorRT 10.5.0 – Working with Quantized Types
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/work-quantized-types.html
author: 
published: 
created: 2026-11-20
description: TensorRT 量化型別完整指南：INT8/INT4/FP8/FP4 支援、PTQ/QAT 工作流程、顯式與隱式量化差異、量化粒度與動態量化。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/InferenceLibrary
tags:
  - TensorRT
  - quantization
  - INT8
  - FP8
  - INT4
  - FP4
  - PTQ
  - QAT
  - inference
  - nvidia
---

# Working with Quantized Types

## 量化簡介

TensorRT 透過量化技術提升推論效能，以低精度資料型別表示浮點數值，降低記憶體占用並加速計算。

**支援的量化資料型別：**

| 型別 | 位元數 | 說明 |
|------|--------|------|
| INT8 | 8-bit 整數（有號） | 最廣泛支援 |
| INT4 | 4-bit 整數（有號） | 僅限 Weight-only Quantization |
| FP8E4M3 | 8-bit 浮點（4 指數 + 3 尾數）| Hopper+ 加速 |
| FP4E2M1 | 4-bit 浮點（2 指數 + 1 尾數）| Blackwell+ |

TensorRT 採用**對稱量化（Symmetric Quantization）**，將激活值與權重映射至以零為中心的量化值，轉換僅需一個縮放因子（scale factor）。

---

## 量化工作流程

### Post-Training Quantization（PTQ）
- 對預訓練模型進行量化，**不需重新訓練**
- 需提供「校正資料集（calibration data）」計算量化參數
- 適用場景：資源有限或資料隱私限制無法重新訓練時
- 缺點：複雜模型或敏感層可能有精度下降

### Quantization-Aware Training（QAT）
- 訓練期間模擬量化效果
- 訓練過程主動補償量化/反量化的誤差
- 精度恢復效果優於 PTQ
- 缺點：耗時較長，需完整標記訓練資料集

**TensorRT Model Optimizer** 是 NVIDIA 提供的 Python 工具包：
- 支援建立 QAT 模型（與 TensorRT 優化流程完全相容）
- 提供 PTQ recipe（支援 PyTorch 與 ONNX 格式）

---

## 顯式量化 vs 隱式量化

> ⚠️ **隱式量化已棄用**，強烈建議遷移至顯式量化（通常透過 TensorRT Model Optimizer 建立模型）。

### 顯式量化（Explicit Quantization）—— 推薦方式
- 網路中存在 `IQuantizeLayer`（Q）和 `IDequantizeLayer`（DQ）節點
- **Q/DQ 節點**明確控制量化與反量化的位置
- 保留模型語義，精度接近原始深度學習框架
- ONNX 匯出的模型天然採用顯式量化（fake-quantization → Q/DQ 對）

> ⚠️ 使用 Q/DQ 節點的模型，**不可**外部提供 calibration table，scale 已嵌入 Q/DQ 節點中。

### 隱式量化（Implicit Quantization）—— 已棄用
- 網路無 Q/DQ 節點，啟用 INT8 + 弱型別（weak typing）
- Builder 自動決定哪些 op 要量化（機會主義）
- 僅支援 INT8，且依賴 weak typing（同樣已棄用）

**比較表：**

| 特性 | 隱式量化（棄用）| 顯式量化（推薦）|
|------|----------------|----------------|
| 支援型別 | INT8 | INT8、FP8、INT4、FP4 |
| 精度控制 | Builder flags + 層級 API | 直接編碼於模型 Q/DQ 節點 |
| API 方式 | 模型 + scales / calibration data | 模型含 Q/DQ 層 |

---

## 量化粒度（Quantization Granularity）

粒度越細 → 精度越高，但管理多個 scale 的運算與記憶體開銷也越大。

### 1. Per-Tensor 量化
- 整個 tensor 共用一個 scalar scale

### 2. Per-Channel 量化
- scale tensor 沿指定軸廣播（通常為 channel 軸）
- 卷積層：量化軸必須是**輸出通道軸（output-channel axis）**
- 以 2D 卷積 KCRS 表示法，K 為輸出通道軸：
  ```
  output[k,c,r,s] := clamp(round(input[k,c,r,s] / scale[k]))   # 量化
  output[k,c,r,s] := input[k,c,r,s] * scale[k]                  # 反量化
  ```

### 3. Block 量化
- tensor 沿某軸切成固定大小的 block，每個 block 共用一個 scale
- 支援最多 3 維輸入
- **INT4 block 量化**：僅支援 Weight-only Quantization（WoQ）
- **FP4 block 量化**：同時支援 weights 與 activations（activations 建議使用 Dynamic Quantization）

Block 量化範例（2D RS 權重，R 軸為 blocking axis，B 為 block size）：
```
output[r,s] = clamp(round(input[r,s] / scale[ceil(r//B), s]))   # 量化
output[r,s] = input[r,s] * scale[ceil(r//B), s]                  # 反量化
```

---

## 四捨五入模式（Rounding Modes）

TensorRT 主要採用 **round-to-nearest-even**（銀行家捨入），避免系統性偏差：

| 情境 | 模式 |
|------|------|
| GPU Kernel 量化（FP32→INT8/FP8/INT4/FP4），顯式量化 | round-to-nearest-with-ties-to-even |
| 隱式量化（INT8 only） | round-to-nearest-with-ties-to-positive-infinity |
| DLA 量化，隱式量化（INT8 only） | round-to-nearest-with-ties-to-even |

---

## 動態量化（Dynamic Quantization）

在**推論期間**根據輸入資料即時計算 scale，僅支援 block 量化粒度。

**優點：**
1. **精度提升**：每個 block 的 scale 對應其實際動態範圍，sub-byte 型別（FP4/INT4）效果尤其顯著
2. **降低 PTQ 開銷**：無需事先校正 scale

scale 計算公式：
```
scale = max_{i∈[0..blockSize-1]}( abs(x_i) / qTypeMax )
```
其中 `qTypeMax` 為量化型別的最大值（如 FP4E2M1 為 6）。

### MX-Compliant 動態量化
遵循 OCP Microscaling Formats（MX）規格 v1.0：
- 每 32 個高精度元素 → 32 個量化輸出值 + 一個 E8M0 scale factor
- 目前 TensorRT 僅支援 **FP8E4M3 向量格式**（稱為 MXFP8）
- scale 採用 E8M0（8-bit exponent-only）格式，向上捨入

---

## 相關參考

- [[TRT1050-IL-Ch06-PrecisionControl]] — Strongly Typed Networks、層級精度控制
- [[TRT1050-IL-Ch07-IOFormatsSparsity]] — IO 格式、Structured Sparsity
- [[TRT1050-AR-Ch02-Capabilities]] — 量化型別概覽
