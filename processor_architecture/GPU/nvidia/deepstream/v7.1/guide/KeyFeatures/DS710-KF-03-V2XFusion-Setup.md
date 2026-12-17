---
title: DeepStream 7.1 DeepStream-3D Multi-Modal V2XFusion Setup
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_3D_MultiModal_Lidar_Camera_V2XFusion.html
author: NVIDIA
published:
created: 2026-11-23
description: V2XFusion（4 相機 + 4 LiDAR，BEVFusion + BEVHeight，DAIR-V2X）部署：容器啟動、模型與資料集準備、執行與從原始碼建置。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/KeyFeatures
tags:
  - DeepStream
  - deepstream-7.1
  - V2XFusion
  - LiDAR
  - DAIR-V2X
---

# DeepStream 7.1 V2XFusion Setup

## 一、概述

- 處理 **4 相機 + 4 對應 LiDAR**，推論道路物件 3D BBox
- 模型結合 **BEVFusion + BEVHeight**，於 **DAIR-V2X** 資料集預訓練
- 以 `ds3d::datafilter` 做 Triton 推論；結果可與影像 / 投影點雲一起以多種渲染設定顯示

## 二、前置需求

- deepstream-app README 的共通 SDK 前置需求
- deepstream-app-triton README 的 Triton 環境
- GStreamer、Base Plugins、GLES、`libyaml-cpp-dev`

## 三、步驟

### 1. 啟動容器（Jetson 主機手動裝 Triton 者可略過）

```bash
xhost +
export DOCKER_GPU_ARG="--gpus all"                          # x86
# export DOCKER_GPU_ARG="--runtime nvidia --privileged"     # Jetson Orin
docker run $DOCKER_GPU_ARG -it --rm --ipc=host --net=host \
  -v /tmp/.X11-unix:/tmp/.X11-unix -e DISPLAY=$DISPLAY \
  -w /opt/nvidia/deepstream/deepstream/sources/apps/sample_apps/deepstream-3d-lidar-sensor-fusion \
  nvcr.io/nvidia/deepstream:7.1-triton-multiarch
```

```bash
cd /opt/nvidia/deepstream/deepstream/sources/apps/sample_apps/deepstream-3d-lidar-sensor-fusion
# sudo chmod -R a+rw .   # 僅 Jetson 主機
```

### 2. 模型與資料集

- 將預訓練 V2XFusion 模型放到 `v2xfusion/models/v2xfusion`
- 從 AIR-THU/DAIR-V2X 下載 `V2X-Seq-SPD-Example.zip` 放到 `v2xfusion/scripts`（自行確認資料集授權）

### 3. 更新套件、產生 TensorRT engine 與 DS3D 資料集

```bash
sudo pip install --upgrade setuptools packaging
sudo pip cache purge
pip install gdown python-lzf
cd v2xfusion/scripts
gdown 1gjOmGEBMcipvDzu2zOrO9ex_OscUZMYY
./prepare.sh dataset
ls V2X-Seq-SPD-Example.zip     # 確認
```

### 4. 執行

```bash
cd /opt/nvidia/deepstream/deepstream/sources/apps/sample_apps/deepstream-3d-lidar-sensor-fusion
deepstream-3d-lidar-sensor-fusion -c ds3d_lidar_video_sensor_v2x_fusion.yml
```

### 5. 從原始碼建置

```bash
make && sudo make install       # 主程式
cd /opt/nvidia/deepstream/deepstream/sources/libs/ds3d/inference_custom_lib/ds3d_v2x_infer_custom_preprocess
sudo make install
cd ../ds3d_v2x_infer_custom_postprocess
sudo make install
```

## 相關筆記

- [[DS710-KF-01-3D-Sensor-Fusion]]
- [[DS710-Tutorial-DS3D]]
