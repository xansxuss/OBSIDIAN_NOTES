---
title: DeepStream 6.4 官方文件 - TAO Toolkit Integration with DeepStream
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_TAO_integration.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: TAO Toolkit訓練模型與DeepStream的整合方式，PeopleNet/TrafficCamNet/DashCamNet等預訓練模型對應deepstream-app設定檔。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide
tags:
  - DeepStream
  - deepstream-6.4
  - TAO
  - 預訓練模型
  - nvidia
---

# DeepStream 6.4 官方文件 - TAO Toolkit Integration with DeepStream

## 功能概述

**NVIDIA TAO Toolkit** 是一套簡化訓練流程的工具，讓使用者用自己的資料做**遷移學習**，以極少量程式碼打造視覺 AI 模型（可在既有預訓練模型上新增類別，或重新訓練以符合特定場景）。**多數 TAO 訓練出的模型可原生整合進 DeepStream 推論**，若已整合，則由官方參考應用程式 [[DS640-SA-03-deepstream-app]] 直接支援。

## 常見 TAO 預訓練模型用途表

| 模型 | 網路架構 | 類別數 | 典型應用 |
|---|---|---|---|
| **PeopleNet** | DetectNet_v2 (ResNet18/34) | 3 | 智慧建築/零售/醫院的人員偵測與計數、熱力圖、社交距離分析 |
| **TrafficCamNet** | DetectNet_v2 (ResNet18) | 4 | 智慧交通車輛偵測與追蹤 |
| **DashCamNet** | DetectNet_v2 (ResNet18) | 4 | 行車記錄器移動場景中的物件識別 |
| **VehicleMakeNet** | ResNet18分類 | — | 將車輛裁切圖分類為車廠品牌 |
| **VehicleTypeNet** | ResNet18分類 | — | 將車輛裁切圖分類為車型 |
| **License Plate Detection / Recognition** | — | — | 車牌偵測/辨識，搭配獨立的 `deepstream-lpr-app` |

> 上述模型皆可在 NGC（NVIDIA GPU Cloud）取得，且**原生整合於 DeepStream**，執行方式記載於套件內 `samples/configs/tao_pretrained_models/README.md`。

## 使用方式

1. 進入 `/opt/nvidia/deepstream/deepstream-6.4/samples/configs/tao_pretrained_models/`
2. 依需求編輯對應設定檔，例如：
   - `deepstream_app_source1_peoplenet.txt` + `config_infer_primary_peoplenet.txt` + `labels_peoplenet.txt`（PeopleNet）
   - `deepstream_app_source1_trafficcamnet.txt` + `config_infer_primary_trafficcamnet.txt` + `labels_trafficnet.txt`（TrafficCamNet）
   - `deepstream_app_source1_dashcamnet_vehiclemakenet_vehicletypenet.txt`（DashCamNet+二次分類串接範例）
3. 執行：
   ```bash
   deepstream-app -c deepstream_app_source1_peoplenet.txt
   ```

## 更多模型架構支援（deepstream_tao_apps）

除上述原生整合模型外，**更多開放模型架構**（如 YOLOv4、YOLOv5、EfficientDet、Multi_Task 等）須透過獨立的 GitHub 專案 `deepstream_tao_apps`（`https://github.com/NVIDIA-AI-IOT/deepstream_tao_apps`）執行，其設定檔位於該專案的 `deepstream_app_tao_configs` 目錄。

## 相關筆記

- [[DS640-SA-03-deepstream-app]] — 支援這些 TAO 模型的官方參考應用程式
- [[DS640-SA-08-Sample-Configs-Streams]] — `samples/configs/tao_pretrained_models/` 的套件結構說明
- [[DS640-PG-Gst-nvinfer]] — 實際載入並執行這些模型推論的核心插件
