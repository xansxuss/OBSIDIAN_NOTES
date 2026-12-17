---
title: DeepStream 6.4 官方文件 - DeepStream Reference Application (deepstream-audio app)
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_ref_app_audio.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: deepstream-audio(Alpha)建立在deepstream-app之上展示音訊推論，使用SONYC音訊分類ONNX模型。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/Samples
tags:
  - DeepStream
  - deepstream-6.4
  - Samples
  - deepstream-audio
  - nvidia
---

# DeepStream 6.4 官方文件 - DeepStream Reference Application (deepstream-audio app)

## 功能概述

`deepstream-audio` 應用程式建立在 [[DS640-SA-03-deepstream-app]] 之上，用於展示**音訊資料的推論**。本應用程式以**開源形式**隨 DeepStream 6.4 套件發佈，目前標示為 **Alpha** 產品。

展示用的 AI 模型為 **SONYC 音訊分類器**（ONNX 格式），模型檔位於：
```
/opt/nvidia/deepstream/deepstream/samples/models/SONYC_Audio_Classifier/sonyc_audio_classify.onnx
```

## 快速執行方式

```bash
cd /opt/nvidia/deepstream/deepstream/sources/apps/sample_apps/deepstream-audio/configs
deepstream-audio -c ds_audio_sonyc_test_config.txt
```

## 管線概念（GStreamer 等效指令）

```bash
USE_NEW_NVSTREAMMUX=yes gst-launch-1.0 \
uridecodebin uri=file:///opt/nvidia/deepstream/deepstream/samples/streams/sonyc_mixed_audio.wav name=source_0 ! \
queue ! audioconvert ! audioresample ! ...
```

> 此為不含 `nvinferaudio` 元件的音訊渲染管線示範；完整推論管線需串接 `nvinferaudio` 插件做音訊張量化（log-mel 頻譜圖）與推論。

## 相關筆記

- [[DS640-SA-03-deepstream-app]] — 本應用程式所建立的基礎參考應用程式
- [[DS640-PG-Gst-nvdsaudiotemplate]] — 另一個音訊相關的自訂範本插件（與nvinferaudio用途不同）

> 註：負責音訊推論核心運算的 `Gst-nvinferaudio` 插件經查證**未出現於 v7.1 PluginGuide 清單**，但確實存在於 6.4 官方TOC(與nvdsasr、nvds_text_to_speech同列)；由於v7.1資料夾無對應檔案可供結構參照，暫緩獨立建立該插件的 PluginGuide 筆記，待後續視需要以6.4專屬內容補充。
