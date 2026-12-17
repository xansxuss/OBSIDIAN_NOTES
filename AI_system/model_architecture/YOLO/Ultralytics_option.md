---
title: Ultralytics YOLO 完整設定參數參考
source: https://docs.ultralytics.com/modes/train/
author: Ultralytics
published:
created: 2026-07-28
description: Ultralytics YOLO 訓練、推論、資料增強的完整參數表，含輸入來源與結果物件 API。
categorization: AI_system/model_architecture/YOLO
aliases:
  - "Ultralytics option"
tags:
  - Ultralytics
  - YOLOv8
  - 訓練參數
  - 推論
  - 資料增強
  - API
---

## Train Settings

| 參數 | 型別 | 預設值 | 說明 |
|---|---|---|---|
| `model` | `str` | `None` | 模型路徑（.pt 預訓練 或 .yaml 設定） |
| `data` | `str` | `None` | 資料集設定 yaml 路徑 |
| `epochs` | `int` | `100` | 訓練輪數 |
| `batch` | `int/float` | `16` | Batch size（`-1` 自動 60% GPU 記憶體） |
| `imgsz` | `int` | `640` | 訓練圖像尺寸（正方形邊長） |
| `device` | `int/str/list` | `None` | 設備（`0`、`[0,1]`、`cpu`、`mps`） |
| `optimizer` | `str` | `'auto'` | 優化器（SGD/Adam/AdamW/NAdam/RAdam/auto） |
| `lr0` | `float` | `0.01` | 初始學習率 |
| `lrf` | `float` | `0.01` | 最終學習率比例（`lr0 × lrf`） |
| `momentum` | `float` | `0.937` | SGD 動量 / Adam beta1 |
| `weight_decay` | `float` | `0.0005` | L2 正則化 |
| `warmup_epochs` | `float` | `3.0` | 學習率 warmup 輪數 |
| `amp` | `bool` | `True` | 自動混合精度（AMP） |
| `cos_lr` | `bool` | `False` | Cosine 學習率調度 |
| `freeze` | `int/list` | `None` | 凍結前 N 層（transfer learning） |
| `pretrained` | `bool/str` | `True` | 是否使用預訓練權重 |
| `resume` | `bool` | `False` | 從上次 checkpoint 繼續訓練 |
| `patience` | `int` | `100` | Early stopping 等待輪數 |
| `close_mosaic` | `int` | `10` | 最後 N epoch 關閉 Mosaic 增強 |
| `cache` | `bool` | `False` | 圖像快取到記憶體/磁碟 |
| `seed` | `int` | `0` | 隨機種子（可重現性） |
| `save_period` | `int` | `-1` | 每隔 N epoch 儲存 checkpoint（`-1`=關閉） |
| `workers` | `int` | `8` | DataLoader 工作執行緒數 |

### Loss 權重參數
| 參數 | 預設值 | 說明 |
|---|---|---|
| `box` | `7.5` | Box 位置 loss 權重 |
| `cls` | `0.5` | 分類 loss 權重 |
| `dfl` | `1.5` | Distribution Focal Loss 權重 |
| `pose` | `12.0` | Pose 估計 loss 權重 |

---

## Augmentation Settings

| 參數 | 預設值 | 說明 |
|---|---|---|
| `hsv_h` | `0.015` | Hue 色調變化範圍 |
| `hsv_s` | `0.7` | Saturation 飽和度變化 |
| `hsv_v` | `0.4` | Brightness 亮度變化 |
| `degrees` | `0.0` | 隨機旋轉角度 |
| `translate` | `0.1` | 平移比例 |
| `scale` | `0.5` | 縮放比例 |
| `shear` | `0.0` | 剪切角度 |
| `flipud` | `0.0` | 上下翻轉機率 |
| `fliplr` | `0.5` | 左右翻轉機率 |
| `mosaic` | `1.0` | Mosaic 增強機率（4圖合1） |
| `mixup` | `0.0` | Mixup 增強機率 |
| `cutmix` | `0.0` | CutMix 增強機率 |
| `copy_paste` | `0.0` | Copy-Paste 增強（分割任務） |

---

## Inference Settings

### 輸入來源
| 來源 | 範例 | 說明 |
|---|---|---|
| 圖像 | `'image.jpg'` | 單張圖像 |
| 目錄 | `'path/'` | 目錄下所有圖像/影片 |
| 影片 | `'video.mp4'` | 影片檔案 |
| 攝影機 | `0` | 設備索引 |
| 串流 | `'rtsp://...'` | RTSP/RTMP 串流 |
| YouTube | `'https://youtu.be/...'` | YouTube 影片 |
| Tensor | `torch.zeros(16,3,320,640)` | BCHW float32 [0-1] |
| OpenCV | `cv2.imread('image.jpg')` | HWC BGR uint8 |

### 推論參數
| 參數 | 預設值 | 說明 |
|---|---|---|
| `conf` | `0.25` | 信心度閾值 |
| `iou` | `0.7` | NMS IoU 閾值 |
| `imgsz` | `640` | 推論圖像尺寸 |
| `half` | `False` | FP16 半精度推論 |
| `device` | `None` | 推論設備 |
| `max_det` | `300` | 每張圖最大偵測數 |
| `classes` | `None` | 過濾特定類別 |
| `augment` | `False` | Test-Time Augmentation (TTA) |
| `agnostic_nms` | `False` | 跨類別 NMS |
| `stream` | `False` | 返回 generator（長影片省記憶體） |
| `vid_stride` | `1` | 影片幀間隔（跳幀） |

### 視覺化參數
| 參數 | 預設值 | 說明 |
|---|---|---|
| `show` | `False` | 顯示結果視窗 |
| `show_boxes` | `True` | 顯示 bounding box |
| `show_labels` | `True` | 顯示類別標籤 |
| `show_conf` | `True` | 顯示信心度 |
| `save` | `False` | 儲存結果圖像/影片 |
| `save_txt` | `False` | 儲存 YOLO 格式標籤 |
| `save_crop` | `False` | 儲存裁剪的偵測結果 |

---

## Results API

```python
results = model("image.jpg")
r = results[0]

# 主要屬性
r.boxes.xyxy       # 邊界框座標 [x1,y1,x2,y2]
r.boxes.xywh       # 中心點格式 [cx,cy,w,h]
r.boxes.conf       # 信心度
r.boxes.cls        # 類別索引
r.masks.xy         # 分割遮罩（段落座標）
r.keypoints.xy     # 關鍵點座標（Pose）
r.probs.top1       # 分類 Top-1

# 主要方法
r.plot()           # 繪製結果到圖像
r.show()           # 顯示結果
r.save("out.jpg")  # 儲存
r.to_df()          # 轉換為 DataFrame
r.to_json()        # 轉換為 JSON
```

---

## 匯出格式

```python
model.export(format="onnx")       # ONNX
model.export(format="engine")     # TensorRT
model.export(format="tflite")     # TFLite（Jetson/Edge）
model.export(format="coreml")     # CoreML（Apple）
model.export(format="openvino")   # OpenVINO
```

## 相關筆記

- [[YOLO/YOLOv8_yaml架構詳解|YOLOv8 yaml 設定詳解]]
- [[model_architecture/YOLO/YOLOv8_自訂模型訓練教學|YOLOv8 訓練教學]]
- [[deployment/ONNX/onnx_runtime_reference|ONNX Runtime 部署]]
- [[deployment/各推論框架對_Tensor_Layout_的支援與預設|Tensor Layout 推論框架比較]]
