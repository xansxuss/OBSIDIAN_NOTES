---
title: TensorRT 10.5.0 Developer Guide Ch08 - Accuracy Considerations
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/developer-guide/index.html#accuracy-considerations
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: TensorRT 10.5.0 Developer Guide 第 8 章：低精度格式的精度考量、FP16 溢位、敏感運算與緩解策略。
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

# 8. Accuracy Considerations

> 官方頁面：<https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/developer-guide/index.html#accuracy-considerations>（TensorRT 10.5.0，取自官方存檔）；章號與官方一致；官方 PDF `TensorRT-Developer-Guide.pdf` 未能取得（官方站已移除舊版，Wayback 無完整存檔），故此資料夾無 PDF。本篇為繁體中文濃縮重點版，完整內容請見官方頁面。

相關筆記：[[tensorRT]]、[[trtexec_help]]、[[TensorRT_reference]]

## 本章重點

說明使用低精度格式推論時可能出現的精度問題（ULP、FP16 溢位、對精度敏感的運算），以及對應的緩解策略。

## 8.1 低精度格式

- 除了標準的單精度浮點（FP32），TensorRT 支援三種低精度格式：TensorFloat-32（TF32）、半精度（FP16）、Brain Floating Point（BF16）。
- **TF32**：TensorRT 預設啟用；8 位元指數、10 位元尾數，兼具 FP32 的動態範圍與 FP16 的運算效率，吞吐量可比 FP32 提升 3 倍以上。
- **FP16**：5 位元指數、10 位元尾數；速度與記憶體效率佳，但範圍與精度有限，可能出現數值不穩定。
- **BF16**：8 位元指數、7 位元尾數；動態範圍比 FP16 大，但精度較差，適合擔心溢位、但可容忍精度下降的情境。
- 取捨取決於任務需求：速度、記憶體效率或數值精度。

## 8.2 ULP 對大數值的影響

- ULP（Unit in the Last Place）衡量浮點運算的精度，代表兩個相鄰可表示浮點數之間的最小差距；數值愈大，間距愈大。
- 大數值的 ULP 很大，會造成顯著的捨入誤差，誤差累積後可能造成數值不穩定、降低運算精度。
- 某些模型的資料量級會隨著層數增加而變大，尤其是沒有 normalization layer 時（例如串接多個沒有正規化的卷積層會放大量級），低精度格式就難以維持精度。

## 8.3 FP16 溢位

- FP16 的可表示範圍比 FP32、TF32、BF16 窄：5 位元指數使最大值僅 65,504，其餘三者為 8 位元指數。
- 溢位會得到 Inf，進而傳播成 NaN，嚴重破壞模型精度。
- 例：`IReduceLayer` 會累加某一軸上的所有值（min-reduce 與 max-reduce 除外），因此容易溢位。

## 8.4 敏感運算

- 某些運算對精度變化特別敏感，用低精度計算會明顯損失精度。
- 例：Sigmoid、Softmax 因為含指數項，會放大微小的數值差異。

## 8.5 緩解策略

- **混合精度推論**：組合使用 FP16、BF16、TF32、FP32。精度敏感的關鍵運算用 FP32，較不敏感的運算用低精度換取效能；線性運算特別適合低精度，因為除了減少頻寬，運算還能由 Tensor Core 加速。做法是在強型別模式加入 `ICastLayer`，或在弱型別模式設定 layer 精度限制（見 [[TRT1050-DG-Ch06-AdvancedTopics]] 的強型別與精度控制章節）。
- **控制運算精度**：除了設定 layer 的輸入 / 輸出精度，有時也能控制內部運算精度（見 Control of Computational Precision）。
- **量級調整（Magnitude Adjustment）**：縮放輸入資料，避免大量級資料造成精度損失。
- 量化相關精度議題請見 [[TRT1050-DG-Ch07-WorkingWithQuantizedTypes]]。

---
上一篇：[[TRT1050-DG-Ch07-WorkingWithQuantizedTypes]]｜索引：[[tensorRT/v10.5.0/DeveloperGuide/_index|索引]]｜下一篇：[[TRT1050-DG-Ch09-WorkingWithDynamicShapes]]
