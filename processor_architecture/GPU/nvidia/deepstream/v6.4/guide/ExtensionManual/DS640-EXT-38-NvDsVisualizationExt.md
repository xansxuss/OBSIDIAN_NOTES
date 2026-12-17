---
title: DeepStream 6.4 Extensions Manual - NvDsVisualizationExt
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/ExtensionsManual/NvDsVisualizationExt.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: 視覺化元件：NvDsOSD、NvDsTiler、NvDsSegVisual與OSD屬性控制器參數。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-6.4
  - GraphComposer
  - GXF-Extension
  - nvdsosd
  - Tiler
---

# DeepStream 6.4 NvDsVisualizationExt

> `NvDsBlender`、`NvDsTilerEventHandler` 於 PluginGuide 查證之 6.4 官方 36 項插件清單中未見對應 Gst 插件，可能為 7.0+ 才新增，故本篇未收錄；僅收錄已確認適用 6.4 的元件。

## 元件

| 元件 | 基底 | 說明 |
|------|------|------|
| `NvDsOSDPropertyController` | INvDsPropertyController | OSD 屬性控制（connector） |
| `NvDsOSD` | INvDsElement | queue → nvvidconv → queue → nvosd |
| `NvDsTiler` | INvDsElement | 多路拼接成 2D 陣列 |
| `NvDsSegVisual` | INvDsElement | 分割結果視覺化 |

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

## 相關筆記

- [[DS640-PG-Gst-nvdsosd]] / [[DS640-PG-Gst-nvmultistreamtiler]] / [[DS640-PG-Gst-nvsegvisual]]
