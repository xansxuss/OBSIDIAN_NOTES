---
title: TensorRT 8.5.3 Sample Support Guide Ch7 - Object Detection
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-853/sample-support-guide/index.html
author: NVIDIA
published: 2022-12-01
created: 2026-11-20
description: TRT 8.5.3 Sample Support Guide 第七章：物件偵測範例（SSD、Faster RCNN），含 Plugin 使用與後處理說明。
categorization: processor_architecture/GPU/nvidia/tensorRT/v8.5.3
tags:
  - TensorRT
  - 物件偵測
  - SSD
  - YOLO
  - Plugin
  - Sample-Guide
  - v8.5.3
---

# Ch7 Object Detection

## 7.1 範例說明

- **sampleSSD**：Single Shot Detector（SSD）物件偵測
- **sampleUffSSD**：來自 UFF 格式的 SSD 模型（UFF = Universal Framework Format，TF 匯出格式）
- **sampleOnnxMnistCoordConvAC**：含自訂 Plugin 的 ONNX 範例

## 7.2 NMS Plugin

物件偵測後處理（NMS）通常以 Plugin 實作：

```cpp
// nvinfer1::plugin::INMSParameters 設定
// TRT 內建 nmsPlugin 支援 SSD 後處理
auto creator = getPluginRegistry()->getPluginCreator("NMS_TRT", "1");
auto plugin = creator->createPlugin("nms", &fc);
network->addPluginV2(&inputs, 2, *plugin);
```

## 7.3 後處理輸出格式

| 輸出 | 說明 |
|------|------|
| `num_detections` | 每張圖片的偵測框數量 |
| `nmsed_boxes` | 偵測框座標（x1, y1, x2, y2） |
| `nmsed_scores` | 置信度分數 |
| `nmsed_classes` | 類別 ID |

## 相關筆記

- [[TensorRT 8.5.3 Developer Guide Ch10 - Extending TensorRT with Custom Layers]]
- [[TensorRT 8.5.3 Sample Support Guide Ch6 - Image Classification]]
