---
title: DeepStream 6.4 插件指南 - GStreamer Plugin Overview
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_plugin_Intro.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: DeepStream 6.4插件指南總覽，說明SDK以GStreamer框架為基礎、本章節涵蓋的插件輸入輸出與控制參數範圍。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-6.4
  - PluginGuide
  - GStreamer
  - nvidia
---

# DeepStream 6.4 插件指南 - GStreamer Plugin Overview

DeepStream SDK 建構於 **GStreamer** 框架之上。本章節（Plugin Guide）描述 DeepStream 各個 GStreamer 插件的輸入、輸出與控制參數，是開發 DeepStream 應用程式或額外插件的工程師應詳讀的核心章節。官方建議搭配 SDK 內附的範例程式（`sources/apps/sample_apps/`）一併閱讀，以熟悉實際的應用程式與插件開發方式。本章節同時說明 SDK 所使用的 metadata 機制，開發者亦可依此新增自訂的 metadata；並描述如何透過 TensorRT 的 IPlugin 介面實作自訂推論層。

## 本章節涵蓋範圍

依官方 6.4 文件目錄，插件指南涵蓋：MetaData 機制、約 38 個個別插件說明頁（涵蓋前處理、推論、追蹤、批次化、視覺化、編解碼、訊息傳遞、UDP/UCX網路傳輸等類別），詳見 [[_index]] 總覽表。

## 相關筆記

- [[DS640-PG-01-MetaData]] — NvDsBatchMeta 等核心 metadata 結構
- [[DS640-PG-Gst-nvinfer]] — 最核心的推論插件
- [[DS710-PG-00-Plugin-Overview]] — DS 7.1 對應頁面（內容與版本無關，架構相同）
