---
title: DeepStream 7.1 Performance
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_Performance.html
author: NVIDIA
published:
created: 2026-11-23
description: DeepStream 7.1 效能基準：TAO 模型 FPS、參考模型各平台可支撐 1080p30 路數、量測用設定與 cudaDeviceScheduleBlockingSync 說明。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide
tags:
  - DeepStream
  - deepstream-7.1
  - Performance
  - Benchmark
---

# DeepStream 7.1 Performance

> 數據為**端對端**（擷取、解碼、前處理、批次、推論、後處理），關閉輸出渲染以求最大推論吞吐。

## 一、TAO 預訓練模型（`sample_1080p_h265.mp4`，FPS：無 tracker / 有 NvDCF）

| 模型 | 解析度 | 精度 | 平台 FPS |
|------|-------|------|---------|
| PeopleNet ResNet34 | 960×544 | INT8 | AGX Orin 976/626、Orin NX 336/286、Orin Nano 250/217 |
| PeopleNet ResNet34 | 960×544 | INT8 | A100 PCIe 4955/4272、H100 6831/5842、L4 1580/1370 |
| PeopleNet ViT | 960×544 | INT8 | AGX Orin 48/43、Orin NX 17/17、H100 495/461 |
| YOLOv8 / YOLOv8s | 640×640 | INT8 | AGX Orin 750/579、H100（v8s）2993/2826 |
| YOLOv9 / YOLOv9t | 640×640 | FP16 | AGX Orin 474/396、H100（v9t）2688/2541 |

Jetson 上除 PeopleNet ViT 外皆可跑 DLA；DLA 不能同時跑多個模型，部分模型會退回 GPU。

## 二、參考模型（可支撐 1080p 30fps 路數）

設定：PGIE `resnet18_trafficcamnet_pruned.onnx` + IOU tracker + 2 SGIE（VehicleTypes、VehicleMake），關閉 render / OSD / tiling。

| 平台 | H.265 | H.264 |
|------|------:|------:|
| H100 | 229 | 148 |
| A100（GA100） | 180 | 93 |
| L40 | 166 | 75 |
| A30 | 150 | 98 |
| Quadro A6000 | 101 | 49 |
| L4 | 81 | 68 |
| A10 | 79 | 43 |
| L4000 | 76 | 45 |
| A4000 | 49 | 24 |
| T4 | 45 | 31 |
| A2 | 31 | 31 |
| Jetson AGX Orin | 37 | 15 |
| Jetson Orin NX | 16 | 13 |
| Jetson Orin Nano | 13 | 8 |

> 觀察：H.265 路數普遍高於 H.264（相同畫質下位元率較低、NVDEC 負擔較小）。

## 三、測試系統

- 資料中心 GPU：AMD EPYC 主機、Ubuntu 22.04、驅動 535.161.08、CUDA 12.2、TensorRT 8.6.1.6
- Jetson：JetPack 6.0 GA，`nvpmodel -m 0` + `jetson_clocks`

> ⚠️ 官方頁面列出的軟體版本（CUDA 12.2 / TRT 8.6 / JP 6.0）舊於 DS 7.1 實際搭配（CUDA 12.6 / TRT 10.3 / JP 6.1），可能沿用前版測試數據。

## 四、量測設定

```ini
[osd]
enable=0
[tiled-display]
enable=0
[sink0]
enable=1
type=1        # FakeSink
sync=0
[tracker]
enable=1
tracker-width=480
tracker-height=288
ll-lib-file=/opt/nvidia/deepstream/deepstream/lib/libnvds_nvmultiobjecttracker.so
ll-config-file=/opt/nvidia/deepstream/deepstream/samples/configs/deepstream-app/config_tracker_NvDCF_max_perf.yml
#ll-config-file=.../config_tracker_IOU.yml
gpu-id=0
display-tracking-id=1
```

- NvDCF 用 `max_perf` 設定，tracker 解析度對應推論解析度（例 480×272 → 480×288）；IOU 不需對應
- streammux 與 PGIE batch-size = 路數
- 散熱與氣流要足夠才能達到公布數據

## 五、cudaDeviceScheduleBlockingSync

- dGPU 預設開啟：通常可降低 CPU 使用率，效能影響小
- `export NVDS_DISABLE_CUDADEV_BLOCKINGSYNC=1` 可關閉 → 管線受 GPU 限制但 GPU 使用率遠低於 100% 時可嘗試

## 相關筆記

- [[DS710-SA-03-deepstream-app]] — 效能調校
- [[DS710-TS-01-Troubleshooting]] — 效能問題
