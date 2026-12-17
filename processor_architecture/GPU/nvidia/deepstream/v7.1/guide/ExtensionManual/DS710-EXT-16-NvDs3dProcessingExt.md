---
title: DeepStream 7.1 Extensions Manual - NvDs3dProcessingExt
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/ExtensionsManual/NvDs3dProcessingExt.html
author: NVIDIA
published:
created: 2026-11-28
description: DS3D 擴充：NvDs3dSrc / Filter / Sink 以自訂函式庫載入、處理、渲染 3D 資料，以及深度 / 色彩 / 點雲 log probe。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - GXF-Extension
  - DS3D
---

# DeepStream 7.1 NvDs3dProcessingExt

> ⚠️ 7.1 本頁拒絕自動擷取，依通用版同章節整理。

## 中繼資料

| 欄位 | 值 |
|------|----|
| UUID | `ecded987-983c-4fcd-af14-7f961b059c8e` |
| 版本 | 0.4.0（通用版頁面） |

## 元件

| 元件 | 基底 | 參數 | 說明 |
|------|------|------|------|
| `NvDs3dSrc` | INvDsElement | `config-file`（必填）、`out` | 以自訂 dataloader 載入 3D 資料（source） |
| `NvDs3dFilter` | INvDsElement | `config-file`、`in`、`out` | nvds3dfilter：自訂 datafilter 處理 |
| `NvDs3dSink` | INvDsElement | `config-file`（必填）、`in` | 以自訂 datarender 渲染（sink） |
| `NvDs3dDataDepthInfoLogger` | INvDsInPlaceDataHandler | `dump-file-path`、`probe-connector` | 記錄 / 傾印深度資訊 |
| `NvDs3dDataColorInfoLogger` | INvDsInPlaceDataHandler | 同上 | 色彩資訊 |
| `NvDs3dDataPointCloudInfoLogger` | INvDsInPlaceDataHandler | 同上 | 點雲資訊 |

`config-file` 即 DS3D YAML（`ds3d::dataloader` / `datafilter` / `datarender` 區段），寫法見 [[DS710-Tutorial-DS3D]]。

## 相關筆記

- [[DS710-GC-05-Reference-Graphs]] — deepstream-3d-camera
- [[DS710-KF-11-3D-Depth-Camera]]
