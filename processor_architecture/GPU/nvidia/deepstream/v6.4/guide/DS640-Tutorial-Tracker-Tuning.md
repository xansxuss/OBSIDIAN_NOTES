---
title: DeepStream 6.4 官方文件 - NvMultiObjectTracker Parameter Tuning Guide
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_plugin_NvMultiObjectTracker_parameter_tuning_guide.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: NvMultiObjectTracker(NvDCF)參數調校指南，視覺特徵(HOG/ColorNames)大小、搜尋區域、Kalman Filter雜訊變異數等準確度/效能取捨。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide
tags:
  - DeepStream
  - deepstream-6.4
  - Tutorial
  - NvMultiObjectTracker
  - Kalman-Filter
  - nvidia
---

# DeepStream 6.4 官方文件 - NvMultiObjectTracker Parameter Tuning Guide

## 概述

本指南是 [[DS640-PG-Gst-nvtracker]] 底層 **NvMultiObjectTracker** 函式庫的進階參數調校文件，補充官方插件手冊中關於追蹤器的一般性介紹，提供具體範例協助排除問題與微調設定。

## 準確度與效能取捨

### 視覺特徵類型與特徵大小

**NvDCF** 追蹤器可使用多種視覺特徵類型：

| 特徵類型 | 設定參數 |
|---|---|
| HOG（方向梯度直方圖） | `useHog` |
| ColorNames | `useColorNames` |

若兩者皆啟用（`useColorNames: 1` 且 `useHog: 1`），總通道數為 **28**。使用的視覺特徵通道**愈多，追蹤愈準確，但計算複雜度愈高、效能愈差**。

**特徵圖大小**由 `featureImgSizeLevel` 控制，範圍 `1`~`5`，各等級對應解析度：

| Level | 解析度（每通道） |
|---|---|
| 1 | 12×12 |
| 2 | 18×18 |
| 3 | 24×24 |
| 4 | 36×36 |
| 5 | 48×48 |

> 範例：啟用 HOG+ColorNames 且 `featureImgSizeLevel: 5`，則代表物件的視覺特徵維度為 **28×48×48**。

### 搜尋區域（Search Region）

視覺特徵的擷取範圍會比物件 bbox **稍大**，以確保物件在下一幀即使有位移仍落在範圍內，此範圍稱為**搜尋區域**，大小由 `searchRegionPaddingScale` 控制 bbox 的外擴比例。**放大搜尋區域**可降低下一幀跟丟物件的機率，但在固定 `featureImgSizeLevel` 下，過度放大會稀釋每個像素代表的實際區域，可能影響準確度。

> 若單純調低畫面解析度以換取效能，其對準確度的負面影響可能**超過**效能提升的效益，須審慎評估。

### 偵測間隔（Detection Interval）

控制每隔多少幀才執行一次完整偵測（其餘幀靠追蹤器預測），間隔愈長效能愈好但準確度可能下降。

### Late Activation 與 Shadow Tracking

為處理偵測器的**偽陽性（false positive）**與**偽陰性（false negative）**，NvMultiObjectTracker 採用兩項策略：
- **Late Activation**：延後正式建立新追蹤目標的時機，過濾掉短暫出現的偽陽性
- **Shadow Tracking**：物件暫時未被偵測到時，仍依追蹤器預測維持追蹤一段時間，避免偽陰性造成的誤判遺失

### Kalman Filter 參數

追蹤器內建 Kalman Filter，量測資料來自**偵測器**與**追蹤器**兩個不同來源，分別以不同雜訊變異數參數描述：

| 參數 | 說明 |
|---|---|
| `processNoiseVar4Loc` | 位置的過程雜訊變異數 |
| `processNoiseVar4Size` | 尺寸的過程雜訊變異數 |
| `processNoiseVar4Vel` | 速度的過程雜訊變異數 |
| `measurementNoiseVar4Detector` | 偵測器量測雜訊變異數 |
| `measurementNoiseVar4Tracker` | 追蹤器量測雜訊變異數 |

> 概念：`NoiseVar` 愈低代表該來源的量測愈被信任（在 Kalman Filter 加權中權重愈高）；需依實際偵測器穩定度與追蹤器表現調整兩者的相對比例。

## 相關筆記

- [[DS640-PG-Gst-nvtracker]] — NvMultiObjectTracker所屬的官方追蹤插件
