---
title: Ultralytics YOLO 訓練/驗證/推論/輸出參數速查
source: https://docs.ultralytics.com/modes/
author: 
published: 
created: 2026-11-05
description: Ultralytics YOLO CLI/Python API 的 train、val、predict、export 完整參數對照表，含資料增強與輸出格式
categorization: AI_system/model_architecture/YOLO
tags:
  - YOLO
  - ultralytics
  - object-detection
  - training
  - inference
  - export
  - TensorRT
  - ONNX
  - data-augmentation
  - CLI
---

## Train 訓練參數

| 參數 | 型別 | 預設值 | 說明 |
|---|---|---|---|
| `model` | `str` | `None` | 模型檔案，`.pt` 預訓練權重或 `.yaml` 設定檔 |
| `data` | `str` | `None` | 資料集設定檔路徑（如 `coco8.yaml`） |
| `epochs` | `int` | `100` | 總訓練 epoch 數 |
| `time` | `float` | `None` | 最大訓練時間（小時），設定後覆蓋 `epochs` |
| `patience` | `int` | `100` | Early stopping 等待 epoch 數 |
| `batch` | `int/float` | `16` | Batch size；`-1` 自動使用 60% GPU 記憶體；`0.70` 指定使用比例 |
| `imgsz` | `int` | `640` | 訓練輸入影像大小 |
| `save` | `bool` | `True` | 是否儲存 checkpoint 和最終權重 |
| `save_period` | `int` | `-1` | 每 N epoch 儲存一次；-1 停用 |
| `cache` | `bool` | `False` | 影像快取：`True`/`ram`/`disk`/`False` |
| `device` | `int/str/list` | `None` | 裝置：`0`、`[0,1]`、`cpu`、`mps`、`npu`、`-1`（最閒 GPU） |
| `workers` | `int` | `8` | DataLoader worker 數量 |
| `pretrained` | `bool/str` | `True` | 是否從預訓練權重開始；`False` 從隨機初始化 |
| `optimizer` | `str` | `'auto'` | `SGD`/`Adam`/`AdamW`/`NAdam`/`RAdam`/`RMSProp`/`auto` |
| `seed` | `int` | `0` | 隨機種子，確保可重現性 |
| `deterministic` | `bool` | `True` | 強制確定性演算法 |
| `single_cls` | `bool` | `False` | 多類別資料集視為單類別 |
| `rect` | `bool` | `False` | 最小填充策略（矩形 batch） |
| `cos_lr` | `bool` | `False` | 餘弦學習率排程 |
| `close_mosaic` | `int` | `10` | 最後 N epoch 關閉 Mosaic 增強 |
| `resume` | `bool` | `False` | 從最後 checkpoint 繼續訓練 |
| `amp` | `bool` | `True` | 自動混合精度（AMP）訓練 |
| `freeze` | `int/list` | `None` | 凍結前 N 層或指定層（Transfer Learning 用） |
| `lr0` | `float` | `0.01` | 初始學習率 |
| `lrf` | `float` | `0.01` | 最終學習率比例（`lr0 × lrf`） |
| `momentum` | `float` | `0.937` | SGD momentum / Adam beta1 |
| `weight_decay` | `float` | `0.0005` | L2 正則化係數 |
| `warmup_epochs` | `float` | `3.0` | Warmup epoch 數 |
| `box` | `float` | `7.5` | Box loss 權重 |
| `cls` | `float` | `0.5` | Classification loss 權重 |
| `dfl` | `float` | `1.5` | Distribution Focal Loss 權重 |
| `compile` | `bool/str` | `False` | PyTorch 2.x `torch.compile`（`"default"`/`"reduce-overhead"`/`"max-autotune-no-cudagraphs"`） |

---

## 資料增強參數

| 參數 | 預設值 | 適用任務 | 說明 |
|---|---|---|---|
| `hsv_h` | `0.015` | 全部 | Hue 調整比例 |
| `hsv_s` | `0.7` | 全部 | 飽和度調整 |
| `hsv_v` | `0.4` | 全部 | 亮度調整 |
| `degrees` | `0` | detect/segment/pose/obb | 隨機旋轉角度範圍 |
| `translate` | `0.1` | detect/segment/pose/obb | 平移比例 |
| `scale` | `0.5` | 全部 | 縮放倍率範圍 |
| `shear` | `0` | detect/segment/pose/obb | 剪切角度 |
| `perspective` | `0` | detect/segment/pose/obb | 透視變換強度（0~0.001） |
| `flipud` | `0` | 全部 | 垂直翻轉機率 |
| `fliplr` | `0.5` | 全部 | 水平翻轉機率 |
| `mosaic` | `1.0` | detect/segment/pose/obb | Mosaic 增強機率（4 圖合 1） |
| `mixup` | `0` | detect/segment/pose/obb | Mixup 增強機率（2 圖融合） |
| `cutmix` | `0` | detect/segment/pose/obb | CutMix 增強機率 |
| `copy_paste` | `0` | segment | Copy-Paste 增強機率 |
| `auto_augment` | `randaugment` | classify | 自動增強策略 |
| `erasing` | `0.4` | classify | 隨機擦除比例 |

---

## Validation 驗證參數

| 參數 | 預設值 | 說明 |
|---|---|---|
| `data` | `None` | 驗證資料集設定檔 |
| `imgsz` | `640` | 輸入影像大小 |
| `batch` | `16` | Batch size |
| `conf` | `0.001` | 最低信心閾值（OBB 預設 `0.01`） |
| `iou` | `0.7` | NMS IoU 閾值 |
| `max_det` | `300` | 每張圖最大偵測數 |
| `half` | `False` | FP16 推論 |
| `split` | `'val'` | 資料集切分：`val`/`test`/`train` |
| `augment` | `False` | 測試時增強（TTA） |
| `save_json` | `False` | 儲存 COCO 格式 JSON 結果 |
| `save_txt` | `False` | 儲存每張圖的偵測 txt |
| `visualize` | `False` | 視覺化 TP/FP/FN 比對圖 |
| `end2end` | `None` | 覆蓋 YOLO26/YOLOv10 等端對端 NMS 設定 |

---

## Predict 推論參數

| 參數 | 預設值 | 說明 |
|---|---|---|
| `source` | `None` | 輸入來源：影像路徑/資料夾/URL/視訊/攝影機 ID |
| `conf` | `0.25` | 信心閾值 |
| `iou` | `0.7` | NMS IoU 閾值 |
| `imgsz` | `640` | 輸入大小；整數為正方形，`(h, w)` 為矩形 |
| `half` | `False` | FP16 推論 |
| `batch` | `1` | Batch size（僅對資料夾/視訊有效） |
| `max_det` | `300` | 每張圖最大偵測數 |
| `vid_stride` | `1` | 視訊幀間隔（跳幀） |
| `stream_buffer` | `False` | 是否 buffer 串流幀（`False` 丟棄舊幀） |
| `augment` | `False` | TTA |
| `stream` | `False` | 回傳 generator，適合長視訊省記憶體 |
| `classes` | `None` | 只偵測指定 class ID |
| `retina_masks` | `False` | 高解析度遮罩（符合原始影像尺寸） |
| `embed` | `None` | 指定層輸出特徵向量（供下游任務用） |

### 視覺化儲存參數

| 參數 | 預設值 | 說明 |
|---|---|---|
| `show` | `False` | 即時顯示標注結果 |
| `save` | `False` | 儲存標注影像/視訊（CLI 預設 `True`） |
| `save_frames` | `False` | 儲存視訊每幀 |
| `save_txt` | `False` | 儲存 `[class x y w h conf]` 格式 txt |
| `save_crop` | `False` | 儲存偵測框裁切圖 |
| `show_labels` | `True` | 顯示類別標籤 |
| `show_conf` | `True` | 顯示信心分數 |
| `show_boxes` | `True` | 繪製 bbox |
| `line_width` | `None` | bbox 線條寬度（`None` 自動依圖大小） |

---

## Export 輸出參數

| 參數 | 預設值 | 說明 |
|---|---|---|
| `format` | `'torchscript'` | 目標格式（見下方格式表） |
| `imgsz` | `640` | 模型輸入尺寸 |
| `half` | `False` | FP16 量化 |
| `int8` | `False` | INT8 量化（邊緣裝置） |
| `dynamic` | `False` | 動態輸入大小（TRT 使用 INT8 時自動啟用） |
| `simplify` | `True` | ONNX 圖簡化（onnxslim） |
| `opset` | `None` | ONNX opset 版本（None → 最新） |
| `workspace` | `None` | TensorRT 最大工作區空間（GiB），`None` 自動 |
| `nms` | `False` | 在模型內嵌入 NMS |
| `batch` | `1` | 批次推論大小 |
| `device` | `None` | 輸出裝置：GPU/CPU/MPS/NPU/DLA |
| `data` | `'coco8.yaml'` | INT8 量化校準資料集 |

### 支援輸出格式

| 格式 | `format` 參數 | 說明 |
|---|---|---|
| PyTorch | - | `.pt` 原生格式 |
| TorchScript | `torchscript` | `.torchscript` |
| ONNX | `onnx` | 跨平台通用格式 |
| OpenVINO | `openvino` | Intel 加速 |
| **TensorRT** | `engine` | NVIDIA GPU 最快推論 |
| CoreML | `coreml` | Apple 裝置 |
| TF SavedModel | `saved_model` | TensorFlow 通用 |
| TF Lite | `tflite` | 行動裝置 |
| Edge TPU | `edgetpu` | Google Coral |
| NCNN | `ncnn` | ARM 嵌入式 |
| MNN | `mnn` | 阿里行動端推論 |
| RKNN | `rknn` | Rockchip NPU |
| IMX500 | `imx` | Sony IMX500 感測器 |
| ExecuTorch | `executorch` | PyTorch Edge |
| Axelera | `axelera` | Axelera AI 加速卡 |
| DeepX | `deepx` | DeepX NPU |
| Qualcomm QNN | `qnn` | 高通 NPU |

---

## 常用工作流程

### 訓練 + 輸出 TensorRT

```bash
# 訓練
yolo train model=yolo11n.pt data=coco8.yaml epochs=100 imgsz=640

# 輸出 TRT FP16
yolo export model=runs/detect/train/weights/best.pt format=engine half=True device=0

# 驗證 TRT 模型
yolo val model=best.engine data=coco8.yaml
```

### Python API

```python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")

# 訓練
model.train(data="coco8.yaml", epochs=100, imgsz=640, batch=16)

# 推論
results = model.predict("video.mp4", conf=0.3, iou=0.7, stream=True)
for r in results:
    boxes = r.boxes.xyxy   # bbox 座標
    confs = r.boxes.conf   # 信心分數
    clss  = r.boxes.cls    # 類別 ID

# 輸出 ONNX
model.export(format="onnx", simplify=True, dynamic=True)
```

## 相關筆記

- [[小物件偵測技術方法與論文整理]] — 小物件偵測策略
- [[ByteTrack]] — YOLO + ByteTrack MOT pipeline
- [[warpAffine]] — YOLO letterbox 前處理原理
