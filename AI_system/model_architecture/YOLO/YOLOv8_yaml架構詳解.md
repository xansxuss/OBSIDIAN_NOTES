---
title: YOLOv8 yaml 檔案詳解與訓練教學
source: https://yolov5.blog.csdn.net/article/details/124695537
author:
published:
created: 2026-07-28
description: YOLOv8 yaml 設定檔詳細解析與自訂義訓練教學。
categorization: AI_system/model_architecture/YOLO
aliases:
  - YOLOv8
  - YOLOV8
  - YOLOv8 yaml 檔案詳解與訓練教學
tags:
  - YOLOv8
  - YOLO
  - 自訂訓練
  - yaml
  - Ultralytics
---

## 參考資源

| 資源 | 說明 |
|---|---|
| [YOLO yaml 檔案史上最詳細解析](https://yolov5.blog.csdn.net/article/details/124695537) | 完整解析 YOLO 模型 yaml 設定檔，包含 backbone/neck/head 定義 |

## YOLOv8 yaml 結構說明

YOLOv8 透過 yaml 定義模型架構，以下為典型結構：

```yaml
# YOLOv8 模型設定（yolov8n.yaml 示例）
nc: 80          # 類別數量
scales:          # 模型縮放參數 [depth, width, max_channels]
  n: [0.33, 0.25, 1024]
  s: [0.33, 0.50, 1024]
  m: [0.67, 0.75, 768]
  l: [1.00, 1.00, 512]
  x: [1.00, 1.25, 512]

backbone:
  - [-1, 1, Conv, [64, 3, 2]]     # 0-P1/2
  - [-1, 1, Conv, [128, 3, 2]]    # 1-P2/4
  - [-1, 3, C2f, [128, True]]
  # ...

head:
  - [-1, 1, nn.Upsample, [None, 2, 'nearest']]
  # ...
  - [[15, 18, 21], 1, Detect, [nc]]  # 偵測頭
```

## yaml 關鍵欄位說明

| 欄位 | 說明 |
|---|---|
| `nc` | 類別數（Number of Classes）|
| `scales` | 各尺寸模型的深度/寬度縮放比 |
| `backbone` | 特徵提取層定義 |
| `head` | neck + detection head |
| `[-1, N, Module, args]` | 輸入來源, 重複次數, 模組名稱, 參數 |

## YOLOv8 與舊版差異

| 面向 | YOLOv5 | YOLOv8 |
|---|---|---|
| Anchor | Anchor-based | **Anchor-free** |
| Detection Head | Coupled Head | **Decoupled Head** |
| Loss | BCE + CIoU | BCE + DFL + CIoU |
| Backbone | CSPDarknet | C2f |
| 訓練 API | Python/CLI | Ultralytics YOLO API |

## 相關筆記

- [[YOLO/YOLOV7|YOLOv7]]
- [[YOLO/YOLOX架構詳解|YOLOX（Anchor-free 先驅）]]
- [[YOLO/two_decoupled_heads|Decoupled Head 原理]]
- [[YOLO/Ultralytics_option|Ultralytics 完整設定參數]]
- [[model_architecture/YOLO/YOLOv8_自訂模型訓練教學|YOLOv8 訓練教學]]
