---
title: DeepStream 6.4 官方文件 - Performance
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_Performance.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: DS6.4在各TAO預訓練模型(PeopleNet/TrafficCamNet等)於dGPU(T4/A100/A30/A2/A10)與Jetson DLA/GPU的FPS基準測試。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide
tags:
  - DeepStream
  - deepstream-6.4
  - Performance
  - benchmark
  - nvidia
---

# DeepStream 6.4 官方文件 - Performance

## 概述

本頁以 **NVIDIA TAO Toolkit 預訓練模型**與部分開源模型為基準，公布 DeepStream 應用程式在不同硬體平台上的**端到端效能（FPS）**資料。若應用場景符合這些預訓練模型，官方建議優先採用（詳見 [[DS640-TAO-Integration]]），可作為智慧城市/智慧場所等應用的起點。所有模型皆可於 NGC 取得，並已原生整合進 DeepStream，執行方式見：
```
/opt/nvidia/deepstream/deepstream-6.4/samples/configs/tao_pretrained_models/
```

## 測試模型與精度

| 模型架構 | 推論解析度 | 精度 |
|---|---|---|
| PeopleNet - ResNet34 | 960×544 | INT8 |
| TrafficCamNet - ResNet18 | 960×544 | INT8 |
| （搭配）License Plate Detection | 640×480 | INT8 |
| （搭配）License Plate Recognition | 96×48 | INT8 |

## 測試硬體平台

**dGPU 平台**：T4、A100 PCIe、A30、A2、A10
**Jetson 平台**：DLA1/DLA2（部分模型支援）、GPU

## 效能數據摘要（FPS，單串流）

| 模型 | T4 | A100 PCIe | A30 | A2 | A10 |
|---|---|---|---|---|---|
| PeopleNet-ResNet34 | ~355 | — | — | — | ~256 |
| TrafficCamNet-ResNet18 + 車牌偵測+辨識串接 | ~156 | — | — | — | ~118 |

> 上表僅摘要官方文件中部分數字（Jetson DLA 欄位多標示為 `NA`，代表該模型不支援 DLA 加速，須以 GPU 執行）；完整各型號（T4/A100/A30/A2/A10/各代Jetson）效能表請查閱官方原始頁面取得精確數據，此處僅作重點濃縮參考，避免篇幅失真。

## 使用建議

- 效能測試結果可作為**選型與資源規劃**的參考基準，實際效能會因串流數、解析度、批次大小、後處理複雜度而異
- 若預設模型效能不符需求，可考慮使用 [[DS640-PG-Gst-nvinferserver]]（Triton）搭配多實例/多GPU部署，或調整 [[DS640-PG-Gst-nvstreammux]] 的 batch-size 等參數優化吞吐量

## 相關筆記

- [[DS640-TAO-Integration]] — 本頁效能測試所使用的TAO預訓練模型清單
- [[DS640-PG-Gst-nvinfer]] — 實際執行推論並決定效能表現的核心插件
