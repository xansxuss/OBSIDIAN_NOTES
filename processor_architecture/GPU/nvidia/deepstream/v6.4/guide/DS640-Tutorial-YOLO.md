---
title: DeepStream 6.4 官方文件 - Custom YOLO Model in the DeepStream YOLO App
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_custom_YOLO.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: objectDetector_Yolo範例應用程式如何改用自訂YOLOv2/v3/tiny模型，修改NUM_CLASSES_YOLO與anchors等參數。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide
tags:
  - DeepStream
  - deepstream-6.4
  - Tutorial
  - YOLO
  - nvidia
---

# DeepStream 6.4 官方文件 - Custom YOLO Model in the DeepStream YOLO App

## 概述

`objectDetector_Yolo` 範例應用程式提供開源 **YOLOv2、YOLOv3、tiny YOLOv2、tiny YOLOv3、YOLOv3-SPP** 模型的完整運作範例，並示範 TensorRT **INT8 校正**（`yolov3-calibration.table.trt7.0`）。本頁說明如何將範例改為使用**自訂訓練的 YOLO 模型**。

## 設定步驟

**第一步（必要）**：先依 `objectDetector_Yolo` README 編譯並執行開源模型，確認範例能正常運作，作為後續修改的基準。

**改用自訂 YOLOv3 / tiny YOLOv3 模型**：
1. 開啟 `nvdsinfer_custom_impl_Yolo/nvdsparsebbox_Yolo.cpp`
2. 將常數 `NUM_CLASSES_YOLO` 改為自訂模型的類別數（例如 80 類別的 COCO 資料集模型：`static const int NUM_CLASSES_YOLO = 80;`）
3. 依自訂模型的 anchor 設定調整 `kANCHORS`、`kMASKS`（例如 `kMASKS = {{6,7,8},{3,4,5},{0,1,2}}`）
4. 更新 [[DS640-PG-Gst-nvinfer]] 設定檔中對應的 **NMS IOU Threshold** 與 **confidence threshold**：
   ```ini
   [class-attrs-all]
   nms-iou-threshold=0.3
   pre-cluster-threshold=0.7
   ```
   並設定 `cluster-mode=2` 以選用 NMS 演算法
5. 視自訂模型精度需求調整 `network-mode`（如由 `1`=FP16 改為 `0`=FP32 或 `2`=INT8）

**改用自訂 YOLOv2 / tiny YOLOv2 模型**：同樣從修改 `nvdsinfer_custom_impl_Yolo/nvdsparsebbox_Yolo.cpp` 開始，調整對應的類別數與解析邏輯。

## 延伸：社群維護的 DeepStream-Yolo 專案

官方範例僅涵蓋較舊版 YOLO 架構；若需支援 **YOLOv5~YOLOv8、YOLOX、YOLO-NAS、RT-DETR** 等新架構，社群維護的 `marcoslucianops/DeepStream-Yolo`（GitHub）提供對應 DeepStream 6.4 的設定檔與自訂 parser，可作為官方範例的延伸補充。

## 相關筆記

- [[DS640-PG-Gst-nvinfer]] — 本教學中調整NMS/confidence threshold等參數所屬的推論插件
- [[DS640-TAO-Integration]] — 另一條使用預訓練模型（非YOLO）的整合路徑
