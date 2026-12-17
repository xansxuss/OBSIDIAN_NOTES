---
title: DeepStream 6.4 入門指南 Ch2 - Readme First
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_ReadmeFirst.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: DeepStream 6.4 開發前必讀事項：TAO Toolkit模型相容性注意事項、官方文件與論壇等延伸資源。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/GettingStarted
tags:
  - DeepStream
  - deepstream-6.4
  - GettingStarted
  - nvidia
---

# DeepStream 6.4 入門指南 Ch2 - Readme First

## 開發前必讀事項

官方在正式開始開發前，提醒幾個與先前版本行為不同、容易踩坑的重點：

- 若要在 DeepStream 6.4 上執行以 **TAO Toolkit** 訓練的模型，需特別留意模型與 SDK 版本間的相容性要求（例如特定 TAO 版本訓練出的模型搭配對應的 `deepstream_tao_apps` 分支，見 [[DS640-RN]] 提到的 `release/tao5.1_ds6.4ga`）。
- 跨版本模型沿用時（例如沿用舊版 TAO Toolkit 訓練好的模型），需確認推論 pipeline 的前處理設定（如 mean/std normalization、網路輸入尺寸）與新版 SDK 的預設值是否一致，避免精度下降。

## 延伸資源

- **文件**：搭配 TensorRT 官方文件、TAO Toolkit 官方文件一併閱讀，尤其是自訂模型匯出（export）流程的章節
- **論壇**：DeepStream SDK Forum、TensorRT Forum、TAO Toolkit Forum——官方建議開發遇到問題時先搜尋論壇既有討論串

## 相關筆記

- [[DS640-Overview]] — DS 6.4 文件總覽
- [[DS640-RN]] — DS 6.4 Release Notes（TAO整合細節）
- [[DS640-GS-Ch3-Quickstart]] — 接續的安裝/快速啟動指南
