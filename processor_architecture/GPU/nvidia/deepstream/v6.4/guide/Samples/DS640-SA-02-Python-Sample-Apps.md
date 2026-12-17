---
title: DeepStream 6.4 官方文件 - Python Sample Apps and Bindings Source Details
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_Python_Sample_Apps.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: DS6.4 Python範例應用程式與綁定獨立於deepstream_python_apps套件，Gst Python管線建構與MetaData存取說明。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/Samples
tags:
  - DeepStream
  - deepstream-6.4
  - Samples
  - python
  - nvidia
---

# DeepStream 6.4 官方文件 - Python Sample Apps and Bindings Source Details

## 概述

DeepStream **Python 綁定與範例應用程式**為**獨立套件**，並**不**隨 DeepStream SDK 主套件一起發佈，需另外從 GitHub 取得：
`https://github.com/NVIDIA-AI-IOT/deepstream_python_apps`

## 執行環境需求

- Ubuntu 22.04
- DeepStream SDK 6.4（或更新）
- Python 3.10
- Gst Python v1.20.3（若 Jetson 平台缺少 Gst Python，需依 bindings 的 readme 指示安裝）

## 執行方式

1. 進入 `<DeepStream 6.4 ROOT>/sources/deepstream_python_apps`
2. Python 範例應用程式皆位於 `apps/` 目錄底下，進入各應用程式目錄並依照該目錄 README 指示執行

## 管線建構方式

DeepStream 管線可透過 **Gst Python**（GStreamer 框架的 Python 綁定）建構，官方範例的 `main` 函式即為管線建構的具體示範。

## MetaData 存取

Metadata 格式詳見 [[DS640-PG-01-MetaData]] 與 API Guide。SDK 的 MetaData 函式庫本身以 C/C++ 開發，**Python 綁定提供對應的存取介面**，涵蓋：
- 記憶體管理（Memory Management）
- 配置（Allocations）
- 字串存取（String Access，含字串欄位的設定與讀取）

## 相關筆記

- [[DS640-SA-01-C-Sample-Apps]] — 對應的 C/C++ 範例應用程式（隨 SDK 主套件發佈）
- [[DS640-PG-01-MetaData]] — Metadata 格式完整說明
