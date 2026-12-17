---
title: DeepStream 6.4 Extensions Manual - NvDs3dProcessingExt
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/ExtensionsManual/NvDs3dProcessingExt.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: DS3D擴充：NvDs3dSrc/Filter/Sink以自訂函式庫載入、處理、渲染3D資料，以及深度/色彩/點雲log probe。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-6.4
  - GraphComposer
  - GXF-Extension
  - DS3D
---

# DeepStream 6.4 NvDs3dProcessingExt

## 元件

| 元件 | 基底 | 參數 | 說明 |
|------|------|------|------|
| `NvDs3dSrc` | INvDsElement | `config-file`（必填）、`out` | 以自訂 dataloader 載入 3D 資料（source） |
| `NvDs3dFilter` | INvDsElement | `config-file`、`in`、`out` | nvds3dfilter：自訂 datafilter 處理 |
| `NvDs3dSink` | INvDsElement | `config-file`（必填）、`in` | 以自訂 datarender 渲染（sink） |
| `NvDs3dDataDepthInfoLogger` | INvDsInPlaceDataHandler | `dump-file-path`、`probe-connector` | 記錄 / 傾印深度資訊 |
| `NvDs3dDataColorInfoLogger` | INvDsInPlaceDataHandler | 同上 | 色彩資訊 |
| `NvDs3dDataPointCloudInfoLogger` | INvDsInPlaceDataHandler | 同上 | 點雲資訊 |

`config-file` 即 DS3D YAML（`ds3d::dataloader` / `datafilter` / `datarender` 區段），寫法見 [[DS640-Tutorial-DS3D]]。

## 相關筆記

- [[DS640-GC-05-Reference-Graphs]] — deepstream-3d-camera
- [[DS640-KF-08-3D-Depth-Camera]]
