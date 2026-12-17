---
title: DeepStream 6.4 官方文件 - DeepStream Reference Application on GitHub
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_ref_app_github.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: DS6.4官方GitHub參考應用程式清單，含TAO人臉口罩偵測、資料遮蔽(Redaction)等場景化應用與AI模型集。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/Samples
tags:
  - DeepStream
  - deepstream-6.4
  - Samples
  - GitHub
  - nvidia
---

# DeepStream 6.4 官方文件 - DeepStream Reference Application on GitHub

## 概述

除了 SDK 套件內建的範例，NVIDIA 另於 **GitHub**（`NVIDIA-AI-IOT` 組織）提供多個**場景化（use case）參考應用程式**，不隨 SDK 包發佈，需另外下載。

## 場景化應用程式（Use case applications）

| 應用程式 | 說明 |
|---|---|
| **Face Mask Detection**（TAO + DeepStream） | 結合 TAO Toolkit 訓練模型，偵測是否配戴口罩 |
| **Redaction with DeepStream** | 自動偵測並遮蔽影像中的人臉/車牌等隱私資訊 |
| **License Plate Detection and Recognition** | 車牌偵測與辨識 |
| **Arbitrary tiling positions and sizes configuration** | 搭配 [[DS640-PG-Gst-nvmultistreamtiler]] 自訂平鋪版面配置 |

## AI 模型與 DeepStream 特性範例

官方 GitHub 另提供**預訓練 AI 模型**展示與 DeepStream 各項特性（如智慧錄影、自訂 parser 等）的範例程式碼，詳見各子章節連結。

## 相關筆記

- [[DS640-SA-01-C-Sample-Apps]] — SDK 套件內建的範例應用程式（與本頁GitHub額外範例互補）
- [[project-556-ai-alert]] — 使用者自有的AI判釋/告警專案，部分設計理念可與Redaction/場景化應用對照參考
