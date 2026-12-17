---
title: DeepStream 7.1 Ch4 快速啟動指南
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_Quickstart.html
author: NVIDIA
published:
created: 2026-11-23
description: DeepStream 7.1 在 Jetson 與 dGPU 上執行 deepstream-app、無螢幕輸出、Triton 容器與 DLA 設定的快速上手步驟。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/GettingStarted
tags:
  - DeepStream
  - deepstream-7.1
  - Quickstart
  - deepstream-app
  - Triton
  - DLA
---

# DeepStream 7.1 Ch4 快速啟動指南

## 一、Jetson

### 提升時脈（執行應用程式前）

```bash
sudo nvpmodel -m 0
sudo jetson_clocks
```

### 執行參考應用程式 deepstream-app

```bash
cd /opt/nvidia/deepstream/deepstream-7.1/samples/configs/deepstream-app
deepstream-app -c <設定檔路徑>
# 範例
deepstream-app -c source30_1080p_dec_infer-resnet_tiled_display_int8.txt
```

### Jetson 可用設定檔

| 設定檔 | 用途 |
|--------|------|
| `source30_1080p_dec_infer-resnet_tiled_display_int8.txt` | 30 路 1080p 解碼 + 推論 + 拼接顯示 |
| `source30_1080p_dec_preprocess_infer-resnet_tiled_display_int8.txt` | 同上，加前處理 |
| `source4_1080p_dec_infer-resnet_tracker_sgie_tiled_display_int8.txt` | 4 路 + 追蹤 + 次級推論（SGIE） |
| `source1_usb_dec_infer_resnet_int8.txt` | USB 攝影機 |
| `source1_csi_dec_infer_resnet_int8.txt` | CSI 攝影機 |
| `source2_csi_usb_dec_infer_resnet_int8.txt` | CSI + USB 混合 |
| `source6_csi_dec_infer_resnet_int8.txt` | 6 路 CSI |
| `source2_1080p_dec_infer-resnet_demux_int8.txt` | 2 路 + demux 分流輸出 |
| `source4_1080p_dec_infer-resnet_tracker_sgie_tiled_display_int8.yml` | YAML 版 4 路追蹤 |
| `source30_1080p_dec_infer-resnet_tiled_display_int8.yml` | YAML 版 30 路 |
| `source4_1080p_dec_preprocess_infer-resnet_preprocess_sgie_tiled_display_int8.txt` | 主/次級推論皆加前處理 |
| `source2_dewarper_test.txt` | 魚眼校正測試 |

### 操作重點

- 範例設定位於 `/opt/nvidia/deepstream/deepstream-7.1/samples`；`deepstream-app --help` 查看用法
- 要**儲存 TensorRT engine 檔**需以 sudo 執行：`sudo deepstream-app -c <設定檔>`
- 拼接畫面操作：
  - 左鍵點擊某路來源 → 放大；右鍵 → 回到拼接畫面
  - 按 `z` + 列索引 + 欄索引（各 0~9）→ 放大指定來源；再按 `z` 還原
- 第一次使用無 engine 檔的模型，產生 engine 可能需數分鐘；之後會重複使用

### 預編譯範例程式

進入 `sources/apps/sample_apps` 下對應目錄依 README 操作。若 Gst element 建立失敗，清除 GStreamer 快取：

```bash
rm ${HOME}/.cache/gstreamer-1.0/registry.aarch64.bin
```

---

## 二、dGPU（Ubuntu x86）

執行方式與 Jetson 相同（同一目錄、同一指令）。可用設定檔與 Jetson 大致相同，差異如下：

| 差異 | 說明 |
|------|------|
| 多出 | `source4_1080p_dec_infer-resnet_tracker_sgie_tiled_display_int8_gpu1.txt`（指定 GPU 1） |
| 沒有 | CSI 攝影機相關設定檔（`source1_csi_*`、`source2_csi_usb_*`、`source6_csi_*`） |

GStreamer 快取清除路徑改為：

```bash
rm ${HOME}/.cache/gstreamer-1.0/registry.x86_64.bin
```

---

## 三、無螢幕環境輸出

| 情境 | 作法 |
|------|------|
| 有 X server | 建立虛擬顯示（參考 NVIDIA vGPU 文件的 Xorg 設定） |
| 無 X server | 預設的 `nveglglessink` 需要 X，會失敗 → 在設定檔加入 RTSP 輸出 sink 群組（可參考 `source30_..._int8.txt` 中的 `[sink2]`），並將 EGL 渲染 sink 群組設為 `enable=0` |

---

## 四、Triton Inference Server

- DS 7.1 預設搭配 **Triton 24.08**；升級至更新版本請依「DeepStream Triton Migration Guide」操作

### dGPU（x86）容器

```bash
docker pull nvcr.io/nvidia/deepstream:7.1-triton-multiarch
docker run --gpus "device=0" -it --rm \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  -e DISPLAY=$DISPLAY -e CUDA_CACHE_DISABLE=0 \
  nvcr.io/nvidia/deepstream:7.1-triton-multiarch
```

### dGPU on ARM（SBSA / IGX / GH100 / GH200）容器

```bash
docker pull nvcr.io/nvidia/deepstream:7.1-triton-arm-sbsa
sudo docker run -it --rm --runtime=nvidia --network=host \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,video,graphics \
  --gpus all --privileged -e DISPLAY=:0 \
  -v /tmp/.X11-unix:/tmp/.X11-unix -v /etc/X11:/etc/X11 \
  nvcr.io/nvidia/deepstream:7.1-triton-arm-sbsa
```

> ARM/SBSA 容器影像顯示**僅支援 `nv3dsink`**（已知限制的暫行解法）。

兩個容器皆基於 Tritonserver 24.08 + Ubuntu 22.04；首次啟動需數分鐘建立 compute cache。

### Jetson（不使用 Docker）

```bash
cd /opt/nvidia/deepstream/deepstream/samples/
sudo ./triton_backend_setup.sh
```

- 預設下載 Triton Server 2.49；要換版本需修改腳本內的套件路徑
- Backend 安裝於 `/opt/nvidia/deepstream/deepstream/lib/triton_backends`
- 若要改用其他 backend 目錄，在 `infer_config` 的 `model_repo` 區塊設定 `backend_dir`

> 執行 `prepare_classification_test_video.sh` 前，請先看 [[DS710-GS-Ch5-Docker-Containers]] 的注意事項（需 ffmpeg）。

---

## 五、DLA（Jetson AGX Orin / Orin NX）

在 nvinfer 設定檔 `[property]` 群組中：

```ini
[property]
enable-dla=1
use-dla-core=0   # 或 1，選擇兩個 DLA 引擎之一
```

- 每個 nvinfer 實例只能跑在**一個 DLA 引擎或 GPU** 上；多個實例可共用同一個 DLA

| 執行方式 | 環境變數 |
|----------|----------|
| 分開的 process | `CUDA_DEVICE_MAX_CONNECTIONS=1`（在跑 DLA 設定的終端機設定） |
| 單一 process 多設定 | `CUDA_DEVICE_MAX_CONNECTIONS=32` |

```bash
export CUDA_DEVICE_MAX_CONNECTIONS=32
deepstream-app -c <gpu設定> -c <dla0設定> -c <dla1設定>
```

## 相關筆記

- [[DS710-GS-Ch3-Installation]] — 安裝指南
- [[DS710-GS-Ch5-Docker-Containers]] — Docker 容器
- [[DS800-GS-Ch4-Quickstart]] — DS 8.0 快速啟動（可對照）
