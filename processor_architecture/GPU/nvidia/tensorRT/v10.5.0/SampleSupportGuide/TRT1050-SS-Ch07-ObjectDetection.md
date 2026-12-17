---
title: TensorRT 10.5.0 Sample Support Guide Ch07 - Object Detection
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/sample-support-guide/index.html#object-detection
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: TensorRT 10.5.0 Sample Support Guide 第 7 章：物件偵測類 sample（YOLOv3、EfficientDet、TF OD API、Detectron 2）。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/SampleSupportGuide
tags:
  - TensorRT
  - tensorRT
  - nvidia
  - GPU
  - inference
  - v10-5-0
  - sample-support-guide
---

# 7. Object Detection

> 官方頁面：<https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/sample-support-guide/index.html#object-detection>（TensorRT 10.5.0，取自官方存檔）；章號與官方一致；官方 PDF `TensorRT-Sample-Support-Guide.pdf`（同資料夾）。本篇為繁體中文濃縮重點版，完整內容請見官方頁面。

相關筆記：[[trtexec_help]]

## 重點

物件偵測是經典電腦視覺問題：對給定影像偵測、分類並定位所有感興趣的物件（例如自駕車的行人偵測）。本章 sample：yolov3_onnx、efficientdet、tensorflow_object_detection_api、detectron2。

## 7.1 以 ONNX TensorRT backend 做物件偵測（yolov3_onnx）

實作完整的 ONNX pipeline（含前處理與後處理），以 YOLOv3 網路（輸入 608×608）推論，依據 YOLOv3-608 論文。注意：此 sample 不支援 Ubuntu 14.04 及更舊版本，且 `yolov3_to_onnx.py` 腳本不支援 Python 3（官方文字如此；而 TensorRT 10.5 的 Python 為 3.8+，使用前請先看 sample 的 README 確認可行性）。位置：`samples/python/yolov3_onnx`。

## 7.2 EfficientDet（efficientdet）

把 TensorFlow checkpoint 或 saved model 轉成 ONNX，調整 ONNX 圖以相容 TensorRT，再建 engine；附腳本做推論與準確度驗證。位置：`samples/python/efficientdet`。

## 7.3 TensorFlow Object Detection API Model Zoo（tensorflow_object_detection_api）

流程與 EfficientDet 相同：checkpoint / saved model → ONNX → 調整圖 → 建 engine → 推論與準確度驗證。位置：`samples/python/tensorflow_object_detection_api`。

## 7.4 Detectron 2 Mask R-CNN R50-FPN 3x（detectron2）

提供匯出 Detectron 2 模型為 ONNX 的步驟，並以程式碼調整 ONNX 圖使其相容 TensorRT，再建 engine 並做推論與準確度驗證。**此 sample 無法在 Jetson 平台執行**（缺少 `torch.distributed`）；可在 Python 中確認 `torch.distributed.is_available()` 回傳 `True` 才表示平台支援。位置：`samples/python/detectron2`。

---
上一篇：[[TRT1050-SS-Ch06-ImageClassification]]｜索引：[[tensorRT/v10.5.0/SampleSupportGuide/_index|索引]]｜下一篇：[[TRT1050-SS-Ch08-OtherFeatures]]
