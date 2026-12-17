---
title: DeepStream 7.1 Extensions Manual - NvDsVisualizationExt
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/ExtensionsManual/NvDsVisualizationExt.html
author: NVIDIA
published:
created: 2026-11-28
description: 視覺化元件：NvDsOSD、NvDsTiler、NvDsSegVisual、NvDsBlender、Tiler 事件處理與 OSD 屬性控制器參數。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - GXF-Extension
  - nvdsosd
  - Tiler
---

# DeepStream 7.1 NvDsVisualizationExt

> ⚠️ 7.1 本頁拒絕自動擷取，依通用版同章節整理。

## 中繼資料

| 欄位 | 值 |
|------|----|
| UUID | `25903cd4-fc5c-4139-987b-47bb27e8b424` |
| 版本 | 1.4.0（通用版頁面） |

## 元件

| 元件 | 基底 | 說明 |
|------|------|------|
| `NvDsOSDPropertyController` | INvDsPropertyController | OSD 屬性控制（connector） |
| `NvDsOSD` | INvDsElement | queue → nvvidconv → queue → nvosd |
| `NvDsTiler` | INvDsElement | 多路拼接成 2D 陣列 |
| `NvDsSegVisual` | INvDsElement | 分割結果視覺化 |
| `NvDsBlender` | INvDsElement | 多路影像混合 |
| `NvDsTilerEventHandler` | INvDsComponent | Tiler 滑鼠 / 鍵盤事件 |

## NvDsOSD

| 參數 | 預設 | 說明 |
|------|------|------|
| `process-mode` | 0 | 0 CPU、1 GPU |
| `display-bbox` / `display-text` / `display-mask` / `display-clock` | — / True / False / False | 顯示項目 |
| `display-tracking-id` | True | 標籤顯示 ID |
| `bbox-bg-colors` / `bbox-border-colors` | — | `<label>=RGBAhex;...` |
| `border-width` | 0 | |
| `font` / `text-size` / `text-color` / `text-bg-color` | Serif / 0 / 0 / 0 | 文字 |
| `reformat-object-labels` | False | `<primary> [id] <secondary...>` |
| `clock-font` / `clock-font-size` / `clock-color` / `x-clock-offset` / `y-clock-offset` | | 時鐘 |
| `hw-blend-color-attr` | `0,0.0,0.0,0.0,0.0:` | Jetson HW 模式各類別顏色 |
| `gpu-id` / `nvbuf-memory-type` | 0 | |
| `property-controller` | — | NvDsOSDPropertyController |

## NvDsTiler

| 參數 | 預設 |
|------|------|
| `rows` / `columns` | 1 / 1 |
| `width` / `height` | 1920 / 1080 |
| `show-source` | -1（全部） |
| `compute-hw` | 0 |
| `interpolation-method` | 0 |
| `gpu-id` / `nvbuf-memory-type` | 0 |

## NvDsSegVisual

`batch-size`、`width`、`height`（皆必填）、`gpu-id`（0）

## NvDsBlender

| 參數 | 預設 | 說明 |
|------|------|------|
| `background` | 0 | 0 checker、1 black、2 white、3 transparent |
| `batched-background` | True | |
| `latency` / `min-upstream-latency` | 0 | ns |
| `start-time-selection` | 0 | 0 zero、1 first、2 set |
| `video-in-%u` / `video-out` | — | |

## NvDsTilerEventHandler

`handle-mouse-events`（True）、`kb-input`（INvDsKeyboardInput）、`tiler-out`、`latency-probe-connector`、`nvdsosd-prop-controller`、`renderer-prop-controller`

## 相關筆記

- [[DS710-PG-Gst-nvdsosd]] / [[DS710-PG-Gst-nvmultistreamtiler]] / [[DS710-PG-Gst-nvsegvisual]]
