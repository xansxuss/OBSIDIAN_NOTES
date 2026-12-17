---
title: DeepStream 6.4 官方文件 - On the Fly Model Update
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_on_the_fly_model.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: 應用程式不中斷下動態更新推論模型(Alpha,僅deepstream-test5-app支援)，須保持網路架構/類別數一致。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/KeyFeatures
tags:
  - DeepStream
  - deepstream-6.4
  - KeyFeatures
  - OTA
  - nvidia
---

# DeepStream 6.4 官方文件 - On the Fly Model Update

## 功能概述

**On the Fly Model Update**（線上模型更新）讓使用者在**不中斷、不重啟** DeepStream 應用程式的情況下，**動態替換推論模型**，以部署準確度更佳的新模型，達到**零停機**的模型更新。本功能目前為 **Alpha** 階段，**僅在 [[DS640-SA-04-test5]]（deepstream-test5-app）支援**。

## 前提假設（Assumptions）

| 限制 | 說明 |
|---|---|
| 網路參數需一致 | 新模型須與舊模型有**相同的網路參數設定**（解析度、網路架構、類別數等） |
| 須提供引擎/快取檔 | 新模型的 TensorRT 引擎檔（engine file）或快取檔須由開發者自行提供 |
| 僅支援主要GIE | 目前只有 **Primary GIE** 的模型更新機制經過驗證，Secondary GIE 的模型更新未經驗證 |
| 更新過程不應掉幀 | 線上更新過程中不應觀察到丟幀或無推論結果的畫面 |

## 運作方式

1. 執行 `deepstream-test5-app` 時加上 `-o <ota_override_file>` 參數，指定 OTA 覆寫設定檔
2. 執行期間修改該覆寫設定檔內容（例如更新 `model-engine-file` 指向新引擎檔）
3. `deepstream-test5-app` 偵測到檔案內容變更後，**自動啟動模型更新流程**
4. 更新完成後會在日誌輸出 `Model Update Status: Updated model : ...`

> 底層機制透過 [[DS640-PG-Gst-nvinfer]] 的 `model-engine-file` 屬性在執行期動態設定（`g_object_set`）達成；詳細測試步驟可參考 `deepstream-test5-app/README` 的「Section 7」。

## 相關筆記

- [[DS640-SA-04-test5]] — 唯一支援本功能的官方參考應用程式
- [[DS640-KF-02-IoT]] — 雲端可透過Cloud-to-Edge雙向訊息觸發線上模型更新
- [[DS640-PG-Gst-nvinfer]] — 本功能底層依賴的推論插件屬性
