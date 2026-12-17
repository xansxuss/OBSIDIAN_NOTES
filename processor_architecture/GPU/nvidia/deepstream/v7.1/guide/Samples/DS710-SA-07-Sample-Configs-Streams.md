---
title: DeepStream 7.1 Sample Configurations and Streams
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_sample_configs_streams.html
author: NVIDIA
published:
created: 2026-11-23
description: DeepStream 7.1 內附設定檔（deepstream-app、Triton、Triton gRPC）、範例串流與範例模型清單。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/Samples
tags:
  - DeepStream
  - deepstream-7.1
  - 設定檔
  - SampleStreams
---

# DeepStream 7.1 Sample Configurations and Streams

## 一、`samples/configs/deepstream-app`

### 應用設定

| 檔案 | 內容 | 平台 |
|------|------|------|
| `source30_1080p_dec_infer-resnet_tiled_display_int8.txt` / `.yml` | 30 路解碼 + 主推論 | dGPU、AGX Orin |
| `source4_1080p_dec_infer-resnet_tiled_display_int8.txt` | 4 路 + 主推論 + 追蹤 + 2 次級分類 | dGPU、AGX Orin |
| `source4_1080p_dec_infer-resnet_tracker_sgie_tiled_display_int8.yml` | 同上 YAML 版 | dGPU、AGX Orin |
| `..._int8_gpu1.txt` | 同上，跑在 GPU 1 | dGPU |
| `source4_..._preprocess_infer-resnet_preprocess_sgie_...txt` | PGIE / SGIE 皆前處理 | dGPU、AGX Orin |
| `source30_..._preprocess_infer-resnet_...txt` | 30 路 + PGIE 前處理 | dGPU、AGX Orin |
| `source1_usb_dec_infer_resnet_int8.txt` | 1 USB 攝影機 | dGPU、Jetson |
| `source1_csi_dec_infer_resnet_int8.txt` | 1 CSI 攝影機 | Jetson |
| `source2_csi_usb_dec_infer_resnet_int8.txt` | CSI + USB | Jetson |
| `source6_csi_dec_infer_resnet_int8.txt` | 6 CSI | Jetson |
| `source2_1080p_dec_infer-resnet_demux_int8.txt` | 2 路 demux 模式 | dGPU、Jetson |
| `sources_30.csv` / `sources_4.csv` | YAML 設定用來源清單 | dGPU、AGX Orin |
| `config_mux_source4.txt` / `config_mux_source30.txt` | 新版 nvstreammux 設定 | dGPU、Jetson |

### 元件設定

| 檔案 | 內容 |
|------|------|
| `config_infer_primary.txt` / `.yml` | 主偵測器 nvinfer |
| `config_infer_secondary_vehiclemake.txt` / `vehicletypes.txt`（及 `.yml`） | 次級分類器 |
| `config_tracker_IOU.yml` | IOU |
| `config_tracker_NvSORT.yml` | NvSORT |
| `config_tracker_NvDeepSORT.yml` | NvDeepSORT |
| `config_tracker_NvDCF_accuracy.yml` / `_perf.yml` / `_max_perf.yml` | NvDCF 精度 / 效能 / 最大效能 |
| `config_preprocess.txt` / `config_preprocess_sgie.txt` | 前處理 PGIE / SGIE 模式 |

## 二、`samples/configs/deepstream-app-triton`

| 檔案 | 內容 |
|------|------|
| `source30_..._int8.txt` | 30 路解碼 + 推論 |
| `source4_..._tracker_sgie_..._int8.txt` | 4 路 + SGIE + 追蹤 |
| `source1_primary_classifier.txt` | 單路整幀分類 |
| `source1_1080p_dec_infer_peoplesemsegnet_shuffle.txt` | 單路語意分割 |
| `source1_primary_detector_peoplenet_transformer.txt` | 單路 PeopleNet Transformer |
| `source1_primary_detector.txt` | 單路 SSD 偵測 |

nvinferserver 設定：`config_infer_plan_engine_primary.txt`、`config_infer_secondary_plan_engine_vehiclemake/vehicletypes.txt`、`config_infer_primary_classifier_densenet_onnx.txt`（DenseNet-121）、`..._inception_graphdef_postprocessInTriton.txt` / `...InDS.txt`（Inception v3，後處理在 Triton / DS）、`..._ssd_inception_v2_coco_2018_01_28.txt`、`..._mobilenet_v1_graphdef.txt`、`..._ssd_mobilenet_v1_coco_2018_01_28.txt`

## 三、`samples/configs/deepstream-app-triton-grpc`

`source30_...txt`、`source4_..._tracker_sgie_...txt`，與 plan engine 版 primary / vehiclemake / vehicletypes nvinferserver 設定（gRPC 模式）。

## 四、其他

`samples/configs/tao_pretrained_models/README.md`：取得 TAO 設定與模型的說明。

## 五、範例串流（`samples/streams`）

| 檔案 | 類型 |
|------|------|
| `sample_1080p_h264.mp4` / `sample_1080p_h265.mp4` | H.264 / H.265 容器 |
| `sample_720p.h264` | H.264 基本串流 |
| `sample_720p.mp4` / `sample_720p_mjpeg.mp4` | 容器 / MJPEG |
| `sample_720p.jpg` / `sample_industrial.jpg` | JPEG |
| `sample_cam5.mp4` / `sample_cam6.mp4` | 360 度相機 |
| `yoga.jpg` / `yoga.mp4` | dewarper 透視投影 |
| `fisheye_dist.mp4` | 魚眼 |
| `sample_qHD.mp4` / `sample_qHD.h264` | MaskRCNN 用 |
| `sample_push.mov` / `sample_ride_bike.mov` / `sample_run.mov` / `sample_walk.mov` | 動作辨識用 |
| `sample_office.mp4` | 容器 |
| `sonyc_mixed_audio.wav` | 音訊 |
| `pointcloud/` | LiDAR 應用輸入 |

## 六、範例模型（`samples/models`）

| 模型 | 架構 | 類別數 | 解析度 |
|------|------|-------|--------|
| 主偵測器 | ResNet18 | 4 | 960×544 |
| 次級車廠分類 | ResNet18 | 20 | 224×224 |
| 次級車型分類 | ResNet18 | 6 | 224×224 |
| 工業分割 | ResNet18 + UNet | 1 | 512×512 |
| 語意分割 | ResNet18 + UNet | 4 | 512×512 |
| 實例分割 | ResNet50 + MaskRCNN | 2 | 1344×832 |

## 相關筆記

- [[DS710-GS-Ch4-Quickstart]]
- [[DS710-SA-03-deepstream-app]]
