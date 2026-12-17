---
title: DeepStream 7.1 TAO Toolkit Integration with DeepStream
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_TAO_integration.html
author: NVIDIA
published:
created: 2026-11-23
description: DeepStream 7.1 整合 TAO 預訓練模型：17 個模型清單、對應部署應用（deepstream-app / deepstream_tao_apps）與設定檔位置。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide
tags:
  - DeepStream
  - deepstream-7.1
  - TAO
  - 預訓練模型
---

# DeepStream 7.1 TAO Toolkit Integration

## 一、概述

- TAO 模型可直接以 DeepStream 範例應用部署
- 分為 **purpose-built**（特定用途預訓練）與 **meta-architecture**（以 Open Images 訓練的骨幹權重，「100+ 種架構與 backbone 組合」）
- DS 7.1 整合 `deepstream_tao_apps` 分支 `release/tao_ds7.1ga`（見 [[DS710-RN]]）

## 二、預訓練模型（皆支援 TAO 微調）

| 模型 | 用途 | NGC | 部署應用 |
|------|------|-----|---------|
| TrafficCamNet | 4 類車輛偵測 | `nvidia/tao/trafficcamnet` | deepstream-app（DLA ✅） |
| PeopleNet | 3 類人員偵測 | `nvidia/tao/peoplenet` | deepstream-app（DLA ✅） |
| DashCamNet | 4 類車輛偵測 | `nvidia/tao/dashcamnet` | deepstream-app（DLA ✅） |
| VehicleMakeNet | ResNet18 20 種車廠 | `nvidia/tao/vehiclemakenet` | deepstream-app（DLA ✅） |
| VehicleTypeNet | ResNet18 6 種車型 | `nvidia/tao/vehicletypenet` | deepstream-app（DLA ✅） |
| CitySemSegFormer | 語意分割 | `nvidia/tao/citysemsegformer` | deepstream-app（DLA ✅） |
| PeopleSemSegNet | 人員分割 | `nvidia/tao/peoplesemsegnet` | — |
| License Plate Detection | 車牌偵測 | `nvidia/tao/lpdnet` | deepstream_tao_apps |
| License Plate Recognition | 車牌字元辨識 | `nvidia/tao/lprnet` | deepstream_tao_apps |
| OCDNet | 文字區域偵測 | `nvidia/tao/ocdnet` | deepstream_tao_apps |
| OCRNet | 文字辨識（接 OCDNet） | `nvidia/tao/ocrnet` | deepstream_tao_apps |
| Retail Object Detection | DINO 結帳商品偵測 | `nvidia/tao/retail_object_detection` | deepstream_tao_apps |
| Retail Object Recognition | 結帳商品 embedding | `nvidia/tao/retail_object_recognition` | deepstream_tao_apps |
| ReIdentificationNet | 跨場景人員 Re-ID embedding | `nvidia/tao/reidentificationnet` | deepstream_tao_apps |
| PoseClassificationNet | 骨架姿態分類 | `nvidia/tao/poseclassificationnet` | deepstream_tao_apps |
| PeopleNet Transformer | 3 類人員偵測（Transformer） | `nvidia/tao/peoplenet_transformer` | deepstream_tao_apps（DLA ❌） |
| BodyPose3DNet | 3D 姿態 34 關鍵點 | `nvidia/tao/bodypose3dnet` | deepstream_tao_apps |

> deepstream_tao_apps 系列不支援 DLA。

## 三、設定檔位置

| 來源 | 路徑 |
|------|------|
| deepstream-app 模型範例設定 | `deepstream_tao_apps` repo 的 `deepstream_app_tao_configs/` |
| 預訓練模型取得說明 | `/opt/nvidia/deepstream/deepstream/samples/configs/tao_pretrained_models/README.md` |

## 四、部署流程（概要）

```bash
git clone -b release/tao_ds7.1ga https://github.com/NVIDIA-AI-IOT/deepstream_tao_apps
cd deepstream_tao_apps
./download_models.sh                  # 下載 ONNX 模型
export CUDA_VER=12.6 && make
./apps/tao_detection/ds-tao-detection -c configs/nvinfer/peoplenet_tao/config_infer_primary_peoplenet.txt \
  -i file:///opt/nvidia/deepstream/deepstream/samples/streams/sample_720p.mp4
```

> 指令依 deepstream_tao_apps README 慣例整理；7.1 搭配 TensorRT 10.3，舊版 TAO `.etlt` / UFF 不再支援，請使用 ONNX（見 [[DS710-GS-Ch2-Migration-Guide]]）。

## 相關筆記

- [[DS710-PG-Gst-nvinfer]] — `onnx-file`、`tlt-encoded-model`
- [[DS800-TAO-Integration]] — DS 8.0 版本
