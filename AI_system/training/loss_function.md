---
title: 深度學習損失函數參考資源
source: https://zhuanlan.zhihu.com/p/377799012
author: 
published: 
created: 2026-11-05
description: 深度學習中 15 種常見損失函數與 PyTorch 實作的參考整理。
categorization: AI_system/training
aliases:
  - "loss function"
tags:
  - 損失函數
  - Loss-Function
  - PyTorch
  - 深度學習
  - 分類
  - 回歸
---

## 常見損失函數分類

### 回歸任務

| 損失函數 | PyTorch | 特性 |
|---|---|---|
| MSE（均方誤差） | `nn.MSELoss` | 對離群值敏感 |
| MAE（平均絕對誤差） | `nn.L1Loss` | 對離群值魯棒 |
| Huber Loss | `nn.HuberLoss` | MSE + MAE 折衷 |
| IoU Loss | 自訂 | 物件偵測 bbox 優化 |
| CIoU / DIoU | 自訂 | YOLOv4 以後標準 |

### 分類任務

| 損失函數 | PyTorch | 特性 |
|---|---|---|
| Cross Entropy | `nn.CrossEntropyLoss` | 多類分類標準 |
| BCE | `nn.BCELoss` | 二元分類 / 多標籤 |
| Focal Loss | 自訂 | 類別不平衡，RetinaNet |
| Label Smoothing CE | `label_smoothing` 參數 | 緩解過度自信 |

### 特殊場景

| 損失函數 | 應用 |
|---|---|
| Triplet Loss | Metric learning（ReID） |
| Contrastive Loss | 對比學習（SimCLR） |
| KL Divergence | 知識蒸餾、VAE |
| Dice Loss | 語意分割 |

---

## 參考資源

| 標題 | 連結 |
|---|---|
| 一文看盡深度學習中的15種損失函數 | [知乎](https://zhuanlan.zhihu.com/p/377799012) |
| 19個損失函數匯總，以Pytorch為例 | [知乎](https://zhuanlan.zhihu.com/p/258395701) |

---

## 相關筆記

- [[training/RLHF/LLM_mode_collapse_與隨機數偏誤|LLM Mode Collapse（RLHF 相關損失設計）]]
- [[model_architecture/YOLO/YOLOX架構詳解|YOLOX（IoU Loss + BCE 組合設計）]]
- [[model_architecture/REID/Mutual_Mean-Teaching|MMT（Triplet + Soft CE）]]
