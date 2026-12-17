---
title: DeepStream 7.1 DeepStream-3D Sensor Fusion Multi-Modal Application and Framework
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_3D_MultiModal_Lidar_Sensor_Fusion.html
author: NVIDIA
published:
created: 2026-11-23
description: deepstream-3d-lidar-sensor-fusion：以 DS3D 框架做 LiDAR + 相機融合，BEVFusion 與 V2XFusion 兩條管線、使用元件、設定檔與執行指令。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/KeyFeatures
tags:
  - DeepStream
  - deepstream-7.1
  - DS3D
  - SensorFusion
  - BEVFusion
  - LiDAR
---

# DeepStream 7.1 DS3D Sensor Fusion 多模態應用與框架

## 一、核心特性

| 環節 | 實作 |
|------|------|
| 相機 | DeepStream 2D 影像管線 + batchMeta |
| LiDAR | 自訂 `ds3d::dataloader`（含前處理選項） |
| 轉接 | `ds3d::databridge`：NvBufSurface / batch meta → tensor 幀，存入 datamap |
| 合併 | `ds3d::datamixer`：相機、LiDAR 等感測資料合併為單一 datamap |
| 推論 | `ds3d::datafilter` + Triton inference filter（自訂前 / 後處理） |
| 視覺化 | datasink + GLES ensemble render 多視角顯示 3D 偵測結果 |

## 二、兩條範例管線

| 管線 | 輸入 | 模型 / 推論 | 顯示 |
|------|------|------------|------|
| **BEVFusion** | 6 相機 + 1 LiDAR | PyTorch BEVFusion（CUDA-BEVFusion，TensorRT/CUDA 加速），經 PyTriton 的 triton-lmm 模組以 **gRPC** 推論 | 6 相機視角各投影 LiDAR + 俯視 + 前視 |
| **V2XFusion** | 1 相機 + 1 LiDAR，batch 4 | BEVFusion + BEVHeight，ONNX 建成 TensorRT，**Triton C API** 本機推論 | 4 組相機 + LiDAR 多視角 |

## 三、DS3D 元件

| 角色 | 函式庫 |
|------|--------|
| dataloader | `libnvds_lidarfileread.so` |
| databridge | `libnvds_3d_video_databridge.so` |
| mixer | `libnvds_3d_multisensor_mixer.so` |
| V2X LiDAR 前處理 filter | `libnvds_3d_lidar_preprocess_datafilter.so` |
| 推論 filter | `libnvds_tritoninferfilter.so` |
| V2X 推論前 / 後處理 | `libnvds_3d_v2x_infer_custom_preprocess.so` / `..._postprocess.so` |
| LiDAR 偵測後處理 | `libnvds_3d_infer_postprocess_lidar_detection.so` |
| 渲染 datasink | `ds3d_gles_ensemble_render` |
| BEVFusion 推論模組 | `triton_lmm`（Python，Apache-2.0） |

## 四、設定檔

| 檔案 | 用途 |
|------|------|
| `ds3d_lidar_plus_multi_cam_bev_fusion.yaml` | BEVFusion，LiDAR 投影回相機 |
| `ds3d_lidar_plus_multi_cam_bev_fusion_with_label.yaml` | BEVFusion，各視角加 3D 框標籤 |
| `ds3d_lidar_video_sensor_v2x_fusion.yml` | V2XFusion |

## 五、需求與平台

- GStreamer、Base Plugins、GLES、`libyaml-cpp-dev`、本機已安裝 DeepStream、可存取顯示（容器外執行顯示）
- BEVFusion：Triton server 須在 **x86 dGPU 容器**；client 管線可在 x86 或 Jetson（Jetson 需改設定）
- V2XFusion：x86 DeepStream-triton 容器；Jetson 可容器或手動裝 Triton 相依於主機

## 六、執行指令

### 主機準備

```bash
export DISPLAY=:0.0
xhost +
cd /opt/nvidia/deepstream/deepstream/sources/apps/sample_apps/deepstream-3d-lidar-sensor-fusion
sudo chmod -R a+rw .
mkdir -p data bevfusion/model_root
```

### BEVFusion（方式一：腳本）

```bash
bevfusion/docker_build_bevfusion_image.sh nvcr.io/nvidia/deepstream:7.1-triton-multiarch
bevfusion/docker_run_generate_trt_engine_models.sh bevfusion/model_root
bevfusion/docker_run_triton_server_bevfusion.sh bevfusion/model_root
export NUSCENE_DATASET_URL="https://github.com/NVIDIA-AI-IOT/deepstream_reference_apps/raw/DS_7.1/deepstream-3d-sensor-fusion/data/nuscene.tar.gz"
bevfusion/docker_run_ds3d_sensor_fusion_bevfusion_pipeline.sh ds3d_lidar_plus_multi_cam_bev_fusion.yaml
```

### V2XFusion

```bash
export DOCKER_GPU_ARG="--gpus all"            # x86
# export DOCKER_GPU_ARG="--runtime nvidia --privileged"   # Jetson Orin
docker run $DOCKER_GPU_ARG -it --rm --ipc=host --net=host \
  -v /tmp/.X11-unix:/tmp/.X11-unix -e DISPLAY=$DISPLAY \
  -w /opt/nvidia/deepstream/deepstream/sources/apps/sample_apps/deepstream-3d-lidar-sensor-fusion \
  nvcr.io/nvidia/deepstream:7.1-triton-multiarch

# 容器內
pip install gdown python-lzf
cd v2xfusion/scripts && gdown 1gjOmGEBMcipvDzu2zOrO9ex_OscUZMYY && ./prepare.sh dataset
cd ../.. && deepstream-3d-lidar-sensor-fusion -c ds3d_lidar_video_sensor_v2x_fusion.yml
```

### 從原始碼建置

```bash
make && sudo make install     # 容器內不需 sudo
```

## 相關筆記

- [[DS710-KF-02-BEVFusion-Setup]] / [[DS710-KF-03-V2XFusion-Setup]]
- [[DS710-Tutorial-DS3D]] — DS3D 自訂函式庫
- [[DS710-PG-Gst-nvds3dfilter]] / [[DS710-PG-Gst-nvds3dbridge]] / [[DS710-PG-Gst-nvds3dmixer]]
