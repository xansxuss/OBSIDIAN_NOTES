---
title: CNN 超詳細介紹參考
source: https://blog.csdn.net/qq_42079689/article/details/102642610
author:
published:
created: 2026-07-28
description: CNN 卷積神經網路架構超詳細教學連結，含各層原理說明。
categorization: AI_system/model_architecture
tags:
  - CNN
  - 卷積神經網路
  - 深度學習
  - 參考資源
---

## 學習資源

| 資源 | 說明 |
|---|---|
| [CNN超詳細介紹 - CSDN](https://blog.csdn.net/qq_42079689/article/details/102642610) | 完整介紹 CNN 各層結構：卷積層、池化層、全連接層，含圖解 |

## CNN 核心概念速覽

### 卷積層（Convolutional Layer）
- **目的**：提取局部特徵（邊緣、紋理、形狀）
- **參數共享**：同一個 filter 在整張圖上滑動，大幅減少參數量
- **輸出尺寸**：`(W - F + 2P) / S + 1`（W=輸入, F=filter, P=padding, S=stride）

### 池化層（Pooling Layer）
- **Max Pooling**：取區域最大值，保留最顯著特徵
- **Average Pooling**：取區域平均值，常用於 Global Average Pooling（分類前）

### 全連接層（Fully Connected Layer）
- 將特徵圖攤平後做線性變換
- 現代架構傾向用 Global Average Pooling 取代，以減少過擬合

## 相關筆記

- [[好用的深度學習CNN預訓練模型框架總整理|CNN 預訓練模型演進]]
- [[一文讀懂深度學習中的各種卷積|卷積類型詳解]]
- [[深度學習特徵融合|特徵融合（FPN/BiFPN）]]
