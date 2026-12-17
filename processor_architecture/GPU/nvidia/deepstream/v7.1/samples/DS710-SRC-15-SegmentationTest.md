---
title: DeepStream 7.1 Sample App 原始碼解析 - deepstream-segmentation-test
source: /opt/nvidia/deepstream/deepstream-7.1/sources/apps/sample_apps/deepstream-segmentation-test/README
author: NVIDIA
published:
created: 2026-12-11
description: deepstream-segmentation-test 僅存 README 指標，實際分割範例已移至官方 deepstream_tao_apps 倉庫（tao_segmentation）
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/samples
tags:
  - DeepStream
  - deepstream-7.1
  - sample-code
  - Segmentation
---

# deepstream-segmentation-test

> 此目錄在 DeepStream 7.1 SDK 中**只剩一份 README**，沒有實際原始碼（`.c`/`.cpp`、`Makefile` 皆未隨附）。官方說明分割範例已搬移到獨立倉庫維護，不再內建於 `sample_apps/`。

## README 內容重點

官方指向 [deepstream_tao_apps](https://github.com/NVIDIA-AI-IOT/deepstream_tao_apps) 倉庫中的 `apps/tao_segmentation` 子專案，作為對應的分割範例應用，並要求參考該倉庫根目錄的通用 README 取得建置與執行步驟。

## 備註

- 分割相關元件（`NvDsSegVisual` 分割結果視覺化）參數見 [[DS800-EXT-39-NvDsVisualization]]。
- 若需要實際原始碼解析，須另外取得 `deepstream_tao_apps` 倉庫原始碼，不在本次 `sample_apps/` 範例解析範圍內。

## 相關筆記

- [[DS800-EXT-39-NvDsVisualization]]
