---
title: DeepStream 7.1 C/C++ Sample Apps Source Details
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_C_Sample_Apps.html
author: NVIDIA
published:
created: 2026-11-23
description: DeepStream 7.1 SDK 內附 C/C++ 範例應用（34 個）與插件 / 函式庫原始碼位置總表。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/Samples
tags:
  - DeepStream
  - deepstream-7.1
  - SampleApps
  - Cpp
---

# DeepStream 7.1 C/C++ Sample Apps Source Details

## 一、概述

- 原始碼目錄：`/opt/nvidia/deepstream/deepstream/sources`（Debian / SDK Manager 安裝；tar 包在解壓目錄內）
- Python binding 與範例另外發佈於 `NVIDIA-AI-IOT/deepstream_python_apps`（見 [[DS710-SA-02-Python-Sample-Apps]]）
- 會寫檔的範例（`deepstream-image-meta-test`、`deepstream-testsr`、`deepstream-transfer-learning-app`）需以 **sudo** 執行

```bash
cd /opt/nvidia/deepstream/deepstream/sources/apps/sample_apps/deepstream-test1
export CUDA_VER=12.6
sudo -E make
./deepstream-test1-app ../../../../samples/streams/sample_720p.h264
```

## 二、範例應用（`sources/` 下）

### 入門系列

| 範例 | 路徑 | 重點 |
|------|------|------|
| test1 | `apps/sample_apps/deepstream-test1` | 單路 H.264：解碼 → mux → 主偵測 → OSD → 顯示 |
| test2 | `.../deepstream-test2` | 加 tracker 與兩個次級分類器 |
| test3 | `.../deepstream-test3` | uridecodebin 多來源、批次化、串流 metadata |
| test4 | `.../deepstream-test4` | 產生車 / 人事件訊息 metadata → msgconv / msgbroker |
| test5 | `.../deepstream-test5` | 多路訊息轉換 + broker、RTCP SR 取 UTC 時間戳記（見 [[DS710-SA-04-test5]]） |
| deepstream-app | `.../deepstream-app` | 參考應用原始碼（1 偵測 + 2 分類，見 [[DS710-SA-03-deepstream-app]]） |

### Metadata / 資料存取

| 範例 | 路徑 | 重點 |
|------|------|------|
| 自訂 metadata | `deepstream-user-metadata-test` | 在元件加入自訂 user meta 並於下游讀取 |
| mux 前 metadata | `deepstream-gst-metadata-test` | nvstreammux 前設 meta、之後讀取 |
| tensor meta | `deepstream-infer-tensor-meta-app` | nvinfer tensor 輸出當 metadata（**未預先打包，需自行編譯**） |
| 影像當 metadata | `deepstream-image-meta-test` | 編碼圖片掛為 meta 並存 JPEG |
| appsrc / appsink | `deepstream-appsrc-test` | 非 DS 程式送入 / 取出資料 |
| CUDA appsrc | `deepstream-appsrc-cuda-test` | 外部取得的 CUDA 幀送入管線 |
| 遷移學習 | `deepstream-transfer-learning-app` | 低信心偵測影像存檔供後續訓練 |

### 推論 / 前處理 / 分析

| 範例 | 路徑 | 重點 |
|------|------|------|
| 前處理 | `deepstream-preprocess-test` | 每路 ROI 前處理後推論 |
| 3D 動作辨識 | `deepstream-3d-action-recognition` | 序列批次 2D/3D 動作辨識 + 自訂時序前處理（先看 README 前置需求） |
| 分析 | `deepstream-nvdsanalytics-test` | ROI 過濾、越線、方向、過密 |
| JPEG / MJPEG | `deepstream-image-decode-test` | 影像輸入推論（自訂 decode bin） |
| OpenCV | `deepstream-opencv-test` | dsexample 中使用 OpenCV（編譯需 `WITH_OPENCV=1`） |
| Can 方向 | `deepstream-can-orientation-app` | 以 video template + VPI 樣板比對判斷罐子方向 |
| Triton ensemble | `sources/TritonBackendEnsemble` | ensemble 設定、自訂 C++ backend，多輸入 tensor 取得 stream ID |

### 影像處理 / 錄影

| 範例 | 路徑 | 重點 |
|------|------|------|
| 去畸變 | `deepstream-dewarper-test` | 360 度相機以 CSV 校正、渲染 aisle / spot surface |
| 光流 | `deepstream-nvof-test` | nvof + nvofvisual |
| Smart Record | `deepstream-testsr` | 事件觸發錄影 |
| 音視文字同步（Alpha） | `deepstream-avsync-app` | 同步 nvdsasr 的音訊、影像、文字（需 Riva ASR、Jasper 模型） |

### 3D / 感測器融合

| 範例 | 路徑 | 重點 |
|------|------|------|
| LiDAR + 相機融合 | `deepstream-3d-lidar-sensor-fusion` | BEVFusion（6 相機 + LiDAR）、V2X（1 相機 + LiDAR） |
| 深度相機 | `deepstream-3d-depth-camera` | 深度擷取、渲染、3D 點雲（DS3D） |
| LiDAR 推論 | `deepstream-lidar-inference-app` | 讀點雲 → Triton PointPillars → GLES 渲染 |

### 網路 / 系統

| 範例 | 路徑 | 重點 |
|------|------|------|
| REST server | `deepstream-server` | REST API 執行期控制管線 |
| NMOS | `deepstream-nmos` | DS 作為 NMOS 節點（見 [[DS710-SA-05-nmos]]） |
| UCX | `deepstream-ucx-test` | gst-nvdsucx（kernel 5.15 驗證） |
| 多 GPU NVLink | `deepstream-multigpu-nvlink-test` | gst-nvdsxfer，以 YAML 設定 |
| IPC | `deepstream-ipc-test-app` | Jetson 跨 process 共用解碼 buffer |
| AMQP 測試 | `libs/amqp_protocol_adaptor` | AMQP 協定測試 |
| Azure MQTT 測試 | `libs/azure_protocol_adaptor` | Azure IoT device-to-edge / cloud |

## 三、插件與函式庫原始碼（`sources/` 下）

| 元件 | 路徑 |
|------|------|
| DsExample（自訂演算法樣板） | `gst-plugins/gst-dsexample` |
| nvmsgconv / nvmsgbroker | `gst-plugins/gst-nvmsgconv`、`gst-plugins/gst-nvmsgbroker` |
| nvdspreprocess / nvdspostprocess | `gst-plugins/gst-nvdspreprocess`、`gst-plugins/gst-nvdspostprocess` |
| nvinfer / nvinferserver | `gst-plugins/gst-nvinfer`、`gst-plugins/gst-nvinferserver` |
| NvDsInfer / NvDsInferServer 函式庫 | `libs/nvdsinfer`、`libs/nvdsinferserver` |
| 自訂解析範例 | `libs/nvdsinfer_customparser` |
| nvdsosd / nvdewarper / nvtracker / nvdsanalytics | `gst-plugins/gst-nvdsosd` 等 |
| 新版 nvstreammux | `gst-plugins/gst-nvmultistream2` |
| nvurisrcbin / nvmultiurisrcbin | `gst-plugins/gst-nvurisrcbin`、`gst-plugins/gst-nvmultiurisrcbin` |
| video / audio template + customlib | `gst-plugins/gst-nvdsvideotemplate`（`/customlib_impl`）、`gst-nvdsaudiotemplate` |
| nvdsmetautils + SEI / 音訊 / 影像序列化 | `gst-plugins/gst-nvdsmetautils/{sei,audio_metadata,video_metadata}_serialization` |
| nvvideotestsrc | `gst-plugins/gst-nvvideotestsrc` |
| nvdsspeech / nvdstexttospeech | `gst-plugins/gst-nvdsspeech`、`gst-nvdstexttospeech` |
| NvMsgConv 函式庫 / Kafka adapter | `libs/nvmsgsconv`、`libs/kafka_protocol_adapter` |
| REST server / custom helper | `libs/nvds_rest_server`、`libs/gstnvdscustomhelper` |
| NMOS 函式庫 | `libs/nvdsnmos` |
| DS3D LiDAR 讀檔 / 前處理 | `libs/ds3d/dataloader/lidarsource`、`libs/ds3d/datafilter/lidar_preprocess` |
| DS3D 後處理（BEVFusion / V2X） | `libs/ds3d/inference_custom_lib/ds3d_lidar_detection_postprocess`、`ds3d_v2x_infer_custom_{pre,post}process` |

## 相關筆記

- [[DS710-SA-08-Custom-Gst-Plugin]] — dsexample 詳解
- [[DS800-Samples-C]] — DS 8.0 版本
