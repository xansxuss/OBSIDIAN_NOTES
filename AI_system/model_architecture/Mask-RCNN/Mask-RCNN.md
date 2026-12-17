---
title: Mask-RCNN 與 SAM 比較
source: https://medium.com/@Mert.Cobanov/mask-rcnn-vs-segment-anything-model-a-comparative-study-d2ef73a8de23
author: Mert Cobanov
published:
created: 2026-07-28
description: Mask-RCNN 與 Meta SAM 的架構比較，說明兩者應用場景差異。
categorization: AI_system/model_architecture
tags:
  - Mask-RCNN
  - SAM
  - 實例分割
  - 物件偵測
  - 比較
---

## 參考資源

| 資源 | 說明 |
|---|---|
| [Mask-RCNN vs Segment Anything Model](https://medium.com/@Mert.Cobanov/mask-rcnn-vs-segment-anything-model-a-comparative-study-d2ef73a8de23) | 兩大分割模型的比較研究 |

## Mask-RCNN 架構

```
Input Image
    ↓
Backbone (ResNet + FPN)
    ↓
Region Proposal Network (RPN)
    ↓
ROI Align
    ↓
Classification / BBox Regression / Mask Head (並行三個 head)
```

- 是 Faster-RCNN 的延伸，新增 Mask Head 輸出 pixel-level 分割遮罩
- **ROI Align**：修正 ROI Pooling 的對齊誤差（使用 bilinear interpolation）
- 每個偵測框輸出一個 `28×28` binary mask

## Mask-RCNN vs SAM 比較

| 面向 | Mask-RCNN | SAM（Segment Anything） |
|---|---|---|
| 發布 | Facebook AI, 2017 | Meta AI, 2023 |
| 任務 | 物件偵測 + 實例分割 | 通用提示式分割 |
| 輸入 | 圖像 | 圖像 + Prompt（點/框/文字） |
| 訓練資料 | COCO 等有標注資料集 | SA-1B（11億 masks） |
| 速度 | 中等（需 NMS） | 快（即時分割） |
| 適用場景 | 特定類別的物件偵測+分割 | 任意物件的零樣本分割 |
| 類別限制 | 受訓練類別限制 | 無類別限制 |

## 使用時機建議

- **Mask-RCNN**：已知類別、有標注訓練資料、需要 bounding box + mask
- **SAM**：未知類別、zero-shot 分割、互動式分割、快速標注輔助工具

## 相關筆記

- [[YOLO/YOLOX架構詳解|YOLOX 架構]]
- [[deployment/各推論框架對_Tensor_Layout_的支援與預設|Tensor Layout]]
