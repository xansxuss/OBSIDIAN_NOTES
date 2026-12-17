---
title: YOLOv8 訓練自訂義模型教學
source: https://medium.com/@EricChou711/yolov8-介紹和手把手訓練自訂義模型-752d8d32cb73
author: Eric Chou
published:
created: 2026-07-28
description: YOLOv8 介紹與使用 Ultralytics API 訓練自訂義物件偵測模型的完整教學。
categorization: AI_system/model_architecture/YOLO
aliases:
  - YOLOv8 訓練教學
  - YOLOv8 訓練自訂義模型教學
tags:
  - YOLOv8
  - Ultralytics
  - 自訂訓練
  - 物件偵測
  - Python
---

## 參考資源

| 資源 | 說明 |
|---|---|
| [YOLOv8 介紹與手把手訓練自訂義模型](https://medium.com/@EricChou711/yolov8-%E4%BB%8B%E7%B4%B9%E5%92%8C%E6%89%8B%E6%8A%8A%E6%89%8B%E8%A8%93%E7%B7%B4%E8%87%AA%E8%A8%82%E7%BE%A9%E6%A8%A1%E5%9E%8B-752d8d32cb73) | 完整中文教學 |
| [Train YOLOv8 on Custom Dataset](https://medium.com/@KaziMushfiq1234/train-yolov8-on-a-custom-dataset-for-object-detection-on-local-machine-using-python-6a402a2968de) | 本機端 Python 自訂資料集訓練 |

## Ultralytics YOLOv8 快速開始

```python
from ultralytics import YOLO

# 載入預訓練模型
model = YOLO("yolov8n.pt")  # nano 版本

# 訓練自訂資料集
results = model.train(
    data="custom_data.yaml",
    epochs=100,
    imgsz=640,
    batch=16,
    device=0  # GPU
)

# 驗證
results = model.val()

# 推論
results = model("image.jpg")
results[0].show()  # 顯示結果

# 匯出
model.export(format="onnx")  # 匯出 ONNX
```

## 資料集 yaml 格式

```yaml
# custom_data.yaml
path: /path/to/dataset
train: images/train
val: images/val
test: images/test  # 可選

nc: 3  # 類別數
names: ['cat', 'dog', 'bird']
```

## YOLOv8 模型尺寸比較

| 模型 | 參數量 | mAP (COCO) | 推論速度 |
|---|---|---|---|
| YOLOv8n | 3.2M | 37.3 | 最快 |
| YOLOv8s | 11.2M | 44.9 | 快 |
| YOLOv8m | 25.9M | 50.2 | 中 |
| YOLOv8l | 43.7M | 52.9 | 慢 |
| YOLOv8x | 68.2M | 53.9 | 最慢 |

## 相關筆記

- [[YOLO/YOLOv8_yaml架構詳解|YOLOv8 yaml 設定詳解]]
- [[YOLO/Ultralytics_option|Ultralytics 完整設定參數]]
- [[YOLO/YOLOX架構詳解|YOLOX 架構]]
