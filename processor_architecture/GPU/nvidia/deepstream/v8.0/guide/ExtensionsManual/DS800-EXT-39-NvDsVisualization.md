---
title: "DeepStream 8.0 NvDsVisualizationExt"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/ExtensionsManual/NvDsVisualizationExt.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: DeepStream 視覺化元件：OSD、Tiler、SegVisual、Blender 與 Tiler 滑鼠鍵盤事件處理
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ExtensionsManual
tags:
  - DeepStream
  - ExtensionsManual
  - Visualization
  - NVIDIA
---

視覺化元件。

## 元件總覽

| 元件 | 說明 |
|---|---|
| `NvDsOSDPropertyController` | 控制 `NvDsOSD` 屬性的連接元件 |
| `NvDsOSD` | `NvOSD` bin，內部管線 `queue→nvvidconv→queue→nvosd` |
| `NvDsTiler` | 把多串流 buffer 排成 2D 陣列，內部管線 `queue→nvmultistreamtiler` |
| `NvDsSegVisual` | 分割結果視覺化外掛 |
| `NvDsBlender` | 混合多個視訊串流 |
| `NvDsTilerEventHandler` | 處理 tiler 的滑鼠與鍵盤事件 |

## NvDsOSD

| 參數 | 說明 | 預設 |
|---|---|---|
| `process-mode` | 矩形與文字繪製模式：0 CPU、1 GPU | 0 |
| `gpu-id` | GPU ID | 0 |
| `display-bbox` / `display-text` / `display-mask` | 是否顯示邊界框／文字／instance mask | —／True／False |
| `display-tracking-id` | 物件標籤中顯示追蹤 ID | True |
| `display-clock` | 顯示時鐘 | False |
| `clock-font` / `clock-font-size` / `clock-color` | 時鐘字型／大小／顏色 | —／0 |
| `x-clock-offset` / `y-clock-offset` | 時鐘偏移 | 0 |
| `font` | 物件標籤字型 | Serif |
| `text-size` / `text-color` / `text-bg-color` | 標籤文字大小／顏色／背景（RGBA hex，如 `0xff000044` 為半透明紅） | 0 |
| `border-width` | 邊界框邊框寬度 | 0 |
| `bbox-border-colors` / `bbox-bg-colors` | 各類別邊框／背景色，格式 `<class-label1>=hex1;<class-label2>=hex2`（RGBA hex） | — |
| `hw-blend-color-attr` | 各類別的色彩屬性：`ClassID,r,g,b,a:` | 預設全 0 |
| `reformat-object-labels` | 標籤重新格式化為 `<主要標籤> [tracking-id] <依 component id 排序的次要標籤>` | False |
| `nvbuf-memory-type` | 0 default、1 cuda-pinned、2 cuda-device、3 cuda-unified | 0 |
| `property-controller` | 屬性控制器 | — |
| `video-in` / `video-out` | 多種格式輸入／RGBA 輸出 | — |

## NvDsTiler

| 參數 | 說明 | 預設 |
|---|---|---|
| `rows` / `columns` | 輸出 2D 排列的列數／行數 | 1／1 |
| `width` / `height` | 輸出寬／高（像素） | 1920／1080 |
| `show-source` | 要顯示的來源 ID；-1 為全部排列，否則只把單一來源縮放到輸出 buffer | -1 |
| `compute-hw` | 0 預設、1 GPU、2 VIC | 0 |
| `interpolation-method` | 0 Nearest、1 Bilinear、2–5 Algo-1~4、6 Default | 0 |
| `gpu-id`、`nvbuf-memory-type` | 同上 | 0 |
| `video-in` / `video-out` | video（NV12、RGBA） | — |

## NvDsSegVisual

| 參數 | 說明 |
|---|---|
| `batch-size` | 推論最大批次 |
| `width` / `height` | 輸出批次 buffer 中每個 frame 的寬／高 |
| `gpu-id` | GPU ID（0） |
| `video-in` / `video-out` | video（NV12、RGBA）／RGBA |

## NvDsBlender

| 參數 | 說明 | 預設 |
|---|---|---|
| `background` | 背景：0 checker、1 black、2 white、3 transparent | 0 |
| `batched-background` | 背景是否為 batch | True |
| `latency` | 即時模式額外延遲（ns） | 0 |
| `min-upstream-latency` | 預期稍後才動態接入更高延遲的來源時，用來覆寫上游最小延遲 | 0 |
| `start-time-selection` | 輸出的起始時間：0 zero、1 first、2 set | 0 |
| `start-time` | `start-time-selection=set` 時使用的起始時間 | 最大值 |
| `gpu-id` | GPU ID | 0 |
| `video-in-%u` / `video-out` | on-request 輸入／靜態輸出，video（NV12、RGBA） | — |

## NvDsTilerEventHandler

處理 `NvMultiStreamTiler` 的滑鼠與鍵盤事件：

- 滑鼠左鍵點 tile 中的來源可放大，右鍵回到平鋪檢視。
- 鍵盤輸入 `z<列索引><行索引>` 放大該位置的來源，再按 `z` 回到平鋪檢視。
- 同時切換文字疊加：平鋪檢視時停用，放大單一來源時啟用。

| 參數 | 說明 | 預設 |
|---|---|---|
| `handle-mouse-events` | 處理視訊渲染器上的滑鼠事件（須設定 renderer） | True |
| `kb-input` | 讀取鍵盤輸入的 `NvDsKeyboardInput` | — |
| `latency-probe-connector` | `NvDsProbeConnector`，其 probe 所在的 IO 用於延遲量測 | — |
| `nvdsosd-prop-controller` | `NvDsOSDPropertyController` | — |
| `renderer-prop-controller` | `NvDsVideoRendererPropertyController`（見 [[DS800-EXT-29-NvDsOutputSink]]） | — |
| `tiler-out` | `NvDsProbeConnector` | — |
