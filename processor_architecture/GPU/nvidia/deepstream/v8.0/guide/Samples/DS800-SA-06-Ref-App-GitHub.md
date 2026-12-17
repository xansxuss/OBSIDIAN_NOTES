---
title: "DeepStream 8.0 GitHub 參考應用程式總覽"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_ref_app_github.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-15
description: DeepStream 8.0官方文件連結之NVIDIA-AI-IOT GitHub參考應用清單，涵蓋車牌辨識/多模型平行/OCR/姿態分類等案例
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/Samples
tags:
  - DeepStream
  - NVIDIA
  - 參考應用
  - GitHub
  - 範例程式
---

## 概述

官方文件此頁彙整了額外發布於 [NVIDIA-AI-IOT GitHub](https://github.com/NVIDIA-AI-IOT) 的參考應用程式，依用途分為三大類；官方頁面僅列出標題，未附帶一句話說明，以下分類列表供快速查閱使用場景。

## 一、使用情境應用（Use case applications）

- **DeepStream License Plate detection and recognition** — 車牌偵測與辨識
- **DeepStream parallel multiple models** — 同一管線中平行執行多個模型
- **DeepStream text recognition with OCD/OCR models** — 文字偵測/辨識（OCD/OCR）
- **DeepStream object embedding vector generation** — 物件特徵向量（embedding）產生，可用於比對/檢索
- **DeepStream pose classification** — 姿態分類
- **DeepStream super resolution pipeline with buffer transferring through IPC** — 透過 IPC 跨程序傳遞緩衝區的超解析度（super-resolution）管線

## 二、搭配 AI 模型（AI models with DeepStream）

- **TAO model deployment in DeepStream** — 說明如何將 NVIDIA TAO Toolkit 訓練出的模型部署到 DeepStream 管線

## 三、DeepStream 功能範例（DeepStream feature samples）

- **Runtime source addition/removal with DeepStream** — 執行期動態新增/移除來源（與 [[DS800-SA-04-Ref-App-Test5]] 的 REST API 方式互補，此為另一種實作參考）
- **Anomaly detection using NV Optical Flow using DeepStream** — 以光流（Optical Flow）metadata 做異常偵測
- **MaskTracker in DeepStream** — 遮罩（Mask）層級追蹤
- **Single View 3D Tracking with DeepStream** — 單視角 3D 追蹤
- **Multi-view 3D Tracking with DeepStream** — 多視角 3D 追蹤（對應 PluginGuide 中 [[DS800-PG-Gst-nvds3dfilter]] 等3D插件家族的應用範例）
- **Save image metadata from DeepStream pipeline (Python)** — 以 Python 將管線中的影像metadata存檔
- **Generate RTSP output from the RTSP source with inferencing result (Python)** — 以 Python 將RTSP來源的推論結果重新以RTSP輸出
- **Multiple input streams and multiple separated output streams inferencing (Python)** — 多輸入多輸出獨立串流推論（Python）

## 相關筆記

- [[DS800-SA-02-Python-Sample-Apps]] — 官方內建 Python 範例程式（與此頁的 GitHub 延伸範例互補，不重複）
- [[DS800-PG-Gst-nvof]] / [[DS800-PG-Gst-nvofvisual]] — 光流相關插件
- [[DS800-PG-Gst-nvds3dfilter]] — 3D 追蹤相關插件家族
