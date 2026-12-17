---
title: DeepStream 7.1 DeepStream-3D Multi-Modal BEVFusion Setup
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_3D_MultiModal_Lidar_Camera_BEVFusion.html
author: NVIDIA
published:
created: 2026-11-23
description: BEVFusion（6 相機 + 1 LiDAR）部署：模型下載、PyTriton/Triton server（x86、CC ≥ 8.0）、建置 deepstream-triton-bevfusion 映像與執行管線（已對照本機 README 校正）。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/KeyFeatures
tags:
  - DeepStream
  - deepstream-7.1
  - BEVFusion
  - Triton
  - PyTriton
---

# DeepStream 7.1 BEVFusion Setup

> 本篇已依 `/opt/nvidia/deepstream/deepstream-7.1/sources/apps/sample_apps/deepstream-3d-lidar-sensor-fusion/README` 與 `bevfusion/` 下實際腳本核對校正。

## 一、概述

- 處理 **6 相機 + 1 LiDAR**，使用預訓練 **PyTorch BEVFusion** 模型
- 以 TensorRT + CUDA 最佳化（CUDA-BEVFusion 專案）
- 以 **PyTriton** 為基礎的多模態推論模組 **triton-lmm** 包裝 Python 模型
- 管線以 `ds3d::datafilter` 透過 **gRPC** 呼叫 Triton

## 二、架構

```
[Triton server（x86, CC ≥ 8.0）]  ← PyTriton 託管 BEVFusion
          ▲ gRPC
[DS3D 融合管線（x86 或 Jetson）]
  相機×6 → databridge ┐
  LiDAR  → dataloader ┴→ mixer → datafilter(tritoninferfilter) → GLES ensemble render
```

| 元件 | 需求 |
|------|------|
| Triton server | **x86 + GPU compute capability ≥ 8.0**（Ampere 以後） |
| 融合管線（client） | 任意 x86 或 Jetson |

## 三、步驟

1. 建置 Docker 映像 `deepstream-triton-bevfusion:{DS_VERSION}`（DS 版本 ≥ 7.1；基底映像可在 [NGC deepstream](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/deepstream) 找到）

```bash
cd /opt/nvidia/deepstream/deepstream/sources/apps/sample_apps/deepstream-3d-lidar-sensor-fusion
bevfusion/docker_build_bevfusion_image.sh nvcr.io/nvidia/deepstream:7.1-triton-multiarch
```

2. 下載 CUDA-BEVFusion 模型（需先手動下載，無法自動抓取）

- 至 [nvidia.box.com 模型下載連結](https://nvidia.box.com/shared/static/t1t67uytge97tn4q7xteehtauutaqxz7) 下載 `model.zip`
- 放到 `bevfusion/model_root/model.zip`：

```bash
mkdir bevfusion/model_root
sudo cp {你下載的 model.zip 路徑} \
  /opt/nvidia/deepstream/deepstream/sources/apps/sample_apps/deepstream-3d-lidar-sensor-fusion/bevfusion/model_root/model.zip
```

3. 產生 TensorRT engine（將部分 ONNX 模型以 INT8 精度轉成 TensorRT engine）

```bash
bevfusion/docker_run_generate_trt_engine_models.sh bevfusion/model_root
```

建好的模型會出現在主機端的 `bevfusion/model_root` 目錄。

4. 啟動 Triton server（擇一）

```bash
# 標準 Triton server
bevfusion/docker_run_triton_server_bevfusion.sh bevfusion/model_root

# 或改用 PyTriton（平均效能略低，但相容性相同）
bevfusion/docker_run_pytriton_server_bevfusion.sh bevfusion/model_root
```

5. 下載 nuScenes 範例資料並執行管線

```bash
export NUSCENE_DATASET_URL="https://github.com/NVIDIA-AI-IOT/deepstream_reference_apps/raw/DS_7.1/deepstream-3d-sensor-fusion/data/nuscene.tar.gz"
bevfusion/docker_run_ds3d_sensor_fusion_bevfusion_pipeline.sh ds3d_lidar_plus_multi_cam_bev_fusion.yaml
# 或帶標籤
bevfusion/docker_run_ds3d_sensor_fusion_bevfusion_pipeline.sh ds3d_lidar_plus_multi_cam_bev_fusion_with_label.yaml
```

> nuScenes 範例資料集也可從 NGC 的 [nuscene-dataset-ds3d-bevfusion](https://registry.ngc.nvidia.com/orgs/nvdeepstream/teams/deepstream-3d/resources/nuscene-dataset-ds3d-bevfusion) 資源下載。

6. 方式二：直接進容器執行

```bash
docker run --gpus all -it --rm --ipc=host --net=host --privileged \
  -v /tmp/.X11-unix:/tmp/.X11-unix -e DISPLAY=$DISPLAY \
  -v ./data:/opt/nvidia/deepstream/deepstream/sources/apps/sample_apps/deepstream-3d-lidar-sensor-fusion/data \
  -v ./bevfusion/model_root:/opt/nvidia/deepstream/deepstream/sources/apps/sample_apps/deepstream-3d-lidar-sensor-fusion/bevfusion/model_root \
  -w /opt/nvidia/deepstream/deepstream/sources/apps/sample_apps/deepstream-3d-lidar-sensor-fusion \
  nvcr.io/nvidia/deepstream:7.1-triton-multiarch
deepstream-3d-lidar-sensor-fusion -c ds3d_lidar_plus_multi_cam_bev_fusion.yaml
```

> 使用此方式時，仍需先在另一台（或同一台）x86 機器上保持 Triton server 執行中（`bevfusion/docker_run_triton_server_bevfusion.sh bevfusion/model_root`）。
> Jetson 執行 client 時將 `--gpus all` 改為 `--runtime nvidia`，並修改設定檔中的 Triton gRPC 位址。

## 相關筆記

- [[DS710-KF-01-3D-Sensor-Fusion]]
- [[DS710-KF-03-V2XFusion-Setup]]
