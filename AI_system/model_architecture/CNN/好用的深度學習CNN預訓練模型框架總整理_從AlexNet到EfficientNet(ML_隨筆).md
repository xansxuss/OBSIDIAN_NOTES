---
title: 深度學習 CNN 預訓練模型框架總整理（AlexNet 到 EfficientNet）
source: https://medium.com/jameslearningnote/%E8%B3%87%E6%96%99%E5%88%86%E6%9E%90-%E6%A9%9F%E5%99%A8%E5%AD%B8%E7%BF%92-%E7%AC%AC5-2%E8%AC%9B-%E5%A5%BD%E7%94%A8%E7%9A%84%E6%B7%B1%E5%BA%A6%E5%AD%B8%E7%BF%92cnn%E9%A0%90%E8%A8%93%E7%B7%B4%E6%A8%A1%E5%9E%8B%E6%A1%86%E6%9E%B6%E7%B8%BD%E6%95%B4%E7%90%86-%E5%BE%9Ealexnet%E5%88%B0efficientnet-9f20db591a24
author:
published:
created: 2026-07-28
description: 整理從 AlexNet 到 EfficientNet 的主流 CNN 預訓練模型發展脈絡與核心設計理念。
categorization: AI_system/model_architecture/CNN
aliases:
  - "好用的深度學習CNN預訓練模型框架總整理_從AlexNet到EfficientNet(ML_隨筆)"
tags:
  - CNN
  - 預訓練模型
  - AlexNet
  - VGG
  - ResNet
  - EfficientNet
  - 深度學習
---

## 原文來源

[好用的深度學習 CNN 預訓練模型框架總整理（Medium）](https://medium.com/jameslearningnote/%E8%B3%87%E6%96%99%E5%88%86%E6%9E%90-%E6%A9%9F%E5%99%A8%E5%AD%B8%E7%BF%92-%E7%AC%AC5-2%E8%AC%9B-%E5%A5%BD%E7%94%A8%E7%9A%84%E6%B7%B1%E5%BA%A6%E5%AD%B8%E7%BF%92cnn%E9%A0%90%E8%A8%93%E7%B7%B4%E6%A8%A1%E5%9E%8B%E6%A1%86%E6%9E%B6%E7%B8%BD%E6%95%B4%E7%90%86-%E5%BE%9Ealexnet%E5%88%B0efficientnet-9f20db591a24)

## CNN 預訓練模型發展脈絡

| 年份 | 模型 | 核心創新 |
|---|---|---|
| 2012 | AlexNet | 首次大規模 CNN + GPU 訓練，ReLU 激活 |
| 2014 | VGGNet | 堆疊小尺寸 (3×3) 卷積核加深網路 |
| 2014 | GoogLeNet / Inception v1 | Inception module，多尺度並行卷積 |
| 2015 | ResNet | 殘差連接（skip connection），解決梯度消失 |
| 2016 | DenseNet | 密集連接（每層接到所有後續層） |
| 2017 | MobileNet | 深度可分離卷積，輕量化設計 |
| 2017 | SENet | Squeeze-and-Excitation，通道注意力機制 |
| 2018 | MobileNetV2 | 倒殘差結構（Inverted Residuals）|
| 2019 | EfficientNet | 複合縮放（寬度/深度/解析度）自動平衡 |

## 重要設計理念

### ResNet — 殘差連接

```
output = F(x) + x
```
允許梯度直接回傳，解決深層網路訓練困難問題。

### EfficientNet — 複合縮放

以神經架構搜尋（NAS）找到最佳基礎模型，再以統一縮放係數 `φ` 同時調整：
- **深度**（網路層數）: `d = α^φ`
- **寬度**（通道數）: `w = β^φ`
- **解析度**（輸入圖片大小）: `r = γ^φ`

在相同計算預算下，EfficientNet 在 ImageNet 上明顯優於同期模型。

## 相關筆記

- [[model_architecture/CNN/_index|CNN]]
- [[一文讀懂深度學習中的各種卷積]]
