---
title: TensorRT 10.5.0 – Accuracy Considerations
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/accuracy-considerations.html
author: 
published: 
created: 2026-11-20
description: TensorRT 推論精度注意事項：降精度格式（TF32/FP16/BF16）的 ULP 影響、FP16 溢位問題、混合精度策略，以及量化誤差分析。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/InferenceLibrary
tags:
  - TensorRT
  - accuracy
  - FP16
  - BF16
  - TF32
  - quantization
  - mixed-precision
  - inference
  - nvidia
---

# Accuracy Considerations

## 降精度浮點格式

TensorRT 支援三種降精度格式，各有精度與效能的取捨：

| 格式 | 指數位元 | 尾數位元 | 特性 |
|------|----------|----------|------|
| FP32 | 8 | 23 | 標準單精度，基準 |
| TF32 | 8 | 10 | TensorRT 預設啟用；兼顧 FP32 動態範圍與 FP16 計算效率 |
| FP16 | 5 | 10 | 速度與記憶體效率佳；動態範圍較窄，易溢位 |
| BF16 | 8 | 7 | 動態範圍等同 FP32；精度低於 FP16，適合防溢位場景 |

---

## ULP 對大數值的影響

**ULP（Unit in the Last Place）**：衡量浮點算術精度，代表兩個相鄰浮點數的最小差距，其大小隨數值量級變化。

**問題場景：**
- 數值量級越大 → ULP 越大 → 相鄰浮點數差距越顯著
- 高 ULP 會導致大量級運算時累積捨入誤差，引發數值不穩定
- 無正規化層（normalization layer）的疊加卷積層容易放大數值量級

---

## FP16 溢位問題

FP16 最大可表示值為 **65,504**（FP32/TF32/BF16 的 8-bit 指數範圍遠更大）。

**溢位後果：**
1. 產生 `Inf`（無限大）值
2. `Inf` 傳播造成 `NaN`（非數值）
3. 嚴重降低模型精度

**易溢位操作：** `IReduceLayer`（沿某軸累加，min-reduce/max-reduce 除外）

---

## 敏感計算

某些層對精度變化高度敏感，使用降精度會造成顯著精度損失：

- **Sigmoid / Softmax**：指數函數會放大微小數值差異

---

## 緩解策略

### 混合精度推論（Mixed Precision Inference）
- 關鍵計算（精度敏感）使用 FP32，其餘使用降精度格式
- 線性運算特別適合降精度（頻寬節省 + Tensor Core 加速）
- 實作方式：
  - **強型別模式**：加入 `ICastLayer`
  - **弱型別模式**：設定層級精度約束（`setPrecision`）
- 詳見 [[TRT1050-IL-Ch06-PrecisionControl]]

### 控制計算精度（Control Computation Precision）
- 除層級輸入/輸出精度外，部分層支援控制內部累積精度
- 適用於 GEMM 和正規化層

### 數值縮放（Magnitude Adjustment）
- 對輸入資料進行縮放，防止大量級數據導致的精度損失

---

## 量化誤差分析

### 均勻 vs 非均勻分佈

| 格式 | 分佈類型 | 說明 |
|------|----------|------|
| INT8、INT4 | 均勻量化 | 範圍等分，簡單高效，但不一定最佳捕捉權重分佈 |
| FP8E4M3、FP4E2M1 | 非均勻分佈 | 值集中在 0 附近，更符合神經網路權重與激活值的典型分佈 |

### 兩種量化誤差來源

1. **捨入誤差（Rounding Errors）**
   - 連續值近似至最近量化值時產生
   - TensorRT 使用 round-to-nearest-even（銀行家捨入），減少系統性偏差

2. **截斷誤差（Clamping Errors）**
   - 超出量化範圍的值被截斷至邊界
   - 存在取捨：允許更少截斷 → scale 更大 → 捨入誤差增加

---

## 相關參考

- [[TRT1050-IL-Ch11-QuantizedTypes]] — PTQ/QAT 工作流程、量化型別詳細說明
- [[TRT1050-IL-Ch06-PrecisionControl]] — 層級精度控制、強型別網路
- [[TRT1050-AR-Ch02-Capabilities]] — 量化能力概覽
