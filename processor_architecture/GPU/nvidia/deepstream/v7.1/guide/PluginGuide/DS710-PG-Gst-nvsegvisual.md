---
title: DeepStream 7.1 Gst-nvsegvisual 插件（分割視覺化）
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_plugin_gst-nvsegvisual.html
author: NVIDIA
published:
created: 2026-11-23
description: Gst-nvsegvisual 將 nvinfer 語意分割結果依類別上色輸出（不疊加原圖），屬性 width/height/gpu-id。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-7.1
  - Gst-nvsegvisual
  - Segmentation
---

# DeepStream 7.1 Gst-nvsegvisual 插件（分割視覺化）

## 一、功能概述

- 視覺化**語意分割**結果：每個類別指定不同顏色
- **不會**疊加在原始 NV12 幀上，只輸出分割結果圖

| 方向 | 內容 |
|------|------|
| 輸入 | NV12 / RGBA 幀 + Gst-nvinfer 產生的 `NvDsInferSegmentationMeta`（類別數、像素類別圖、寬高等） |
| 輸出 | 色彩編碼分割圖（不含原圖） |

## 二、GObject 屬性

| 屬性 | 說明 | 範例 |
|------|------|------|
| `gpu-id` | GPU 編號（僅 dGPU） | `gpu-id=0` |
| `width` | 分割輸出寬度（依模型輸出尺寸設定） | `width=512` |
| `height` | 分割輸出高度 | `height=512` |

## 三、範例

```bash
# nvinfer 設定 network-type=2（語意分割）
... ! nvstreammux ... ! nvinfer config-file-path=config_infer_segmentation.txt \
    ! nvsegvisual width=512 height=512 ! nvmultistreamtiler ! nvvideoconvert ! nveglglessink
```

參考範例：`deepstream-segmentation-test`

## 相關筆記

- [[DS710-PG-Gst-nvinfer]] — `segmentation-threshold`、`NvDsInferSegmentationMeta`
