---
title: Distribution Focal Loss (DFL)
source: https://arxiv.org/abs/2006.04388
author: Xiang Li, Wenhai Wang, Lijun Wu, Shuo Chen, Xiaolin Hu, Jun Li, Jiawei Qi, Jian Yang
published: 2020-06-08
created: 2026-07-16
description: 以離散機率分布取代單點預測，解決目標偵測邊界框回歸中邊界模糊性問題的損失函數。
categorization: AI_system/Algorithm/Loss_function
tags:
  - DFL
  - Loss_function
  - 目標偵測
  - bounding-box-regression
  - Focal_Loss
  - YOLOv8
  - anchor-free
---

**Distribution Focal Loss (DFL)** 是一種專門用於目標偵測（Object Detection）中邊界框回歸（Bounding Box Regression）的損失函數。最早在 *Generalized Focal Loss (GFL)* 論文中提出，近年在 [[YOLOV8]]、YOLOv11 等主流 Anchor-Free 偵測模型中被廣泛採用。

## 為什麼需要 DFL？

在傳統目標偵測中，邊界框回歸通常建模為**確定性的狄拉克 δ 分布（Dirac delta distribution）**：模型直接預測一個連續數值（例如用 L1、Smooth L1 或 [[IoU_Loss]] 逼近 Ground Truth 座標 $y$）。

然而這種做法忽略了：

1. **邊界的模糊性（Ambiguity）**：物體因遮擋、陰影、光照、或標記誤差，邊界往往是不確定、模糊的。
2. **缺乏不確定性表達能力**：強迫模型預測絕對精確的單點坐標，在面對模糊邊界時難以收斂、預測不穩定。

![[Pasted_image_20260716173947.jpg]]
> GFL 論文圖示：模糊邊界的預測分布較平緩，清晰邊界則集中且尖銳。

DFL 核心思想：**不直接預測連續值，而是預測離散的機率分布（Probability Distribution）**。

## DFL 的運作機制

### 1. 將空間離散化（Discretization）

假設預測範圍為 $[y_0, y_n]$（YOLO 中通常為 `reg_max`，例如 $[0, 16]$），切成離散整數點 $y_i \in \{y_0, y_1, \dots, y_n\}$。

模型對每個座標輸出 $n+1$ 個值，透過 Softmax 得到機率分布 $\{P(y_0), P(y_1), \dots, P(y_n)\}$。

最終預測座標 $\hat{y}$ 為**期望值（Expectation）**：

$$\hat{y} = \sum_{i=0}^{n} P(y_i) \cdot y_i$$

### 2. 引入 Focal Loss 思想

若僅使用期望值回歸，模型可能產生「多峰分布」（期望值剛好在 $y$，但機率分散於很遠的兩個峰）。

DFL 選取 Ground Truth $y$ 左右相鄰的兩個離散整數點 $y_i$、$y_{i+1}$（$y_i \le y \le y_{i+1}$），強制機率聚焦在這兩點：

$$DFL(S_i, S_{i+1}) = - \left( (y_{i+1} - y)\log(S_i) + (y - y_i)\log(S_{i+1}) \right)$$

其中：
- $S_i = P(y_i)$、$S_{i+1} = P(y_{i+1})$ 為 Softmax 後的機率
- $(y_{i+1} - y)$、$(y - y_i)$ 為距離權重：距 $y$ 越近，分配越多機率

本質是**加權交叉熵損失（Weighted Cross Entropy Loss）**，使機率分布的峰值向 Ground Truth 靠攏。

## 程式碼實作（PyTorch）

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class DistributionFocalLoss(nn.Module):
    def __init__(self):
        super(DistributionFocalLoss, self).__init__()

    def forward(self, pred_dist, target):
        """
        pred_dist: 預測的分布, 形狀為 (N, reg_max + 1)
        target:    真實連續座標, 形狀為 (N,)
        """
        target_left = target.long()          # y_i（左側整數點）
        target_right = target_left + 1       # y_{i+1}（右側整數點）

        weight_left  = target_right - target  # y_{i+1} - y（左點權重）
        weight_right = target - target_left   # y - y_i（右點權重）

        loss_left  = F.cross_entropy(pred_dist, target_left,  reduction='none')
        loss_right = F.cross_entropy(pred_dist, target_right, reduction='none')

        loss = loss_left * weight_left + loss_right * weight_right
        return loss.mean()
```

## 優勢與搭配使用

| 面向 | 說明 |
| --- | --- |
| **優勢** | 遮擋、邊界模糊、小目標場景下大幅提升定位精確度，同時提供合理的置信度資訊 |
| **搭配** | 實務上常與 **CIoU / GIoU Loss** 搭配：前者最佳化整體重疊面積，DFL 精細雕琢邊界精準度 |
| **採用模型** | YOLOv8、YOLOv9、YOLOv10、YOLOv11、RT-DETR |

## 相關筆記

- [[YOLOV8]]
- [[Dot_Product]]
