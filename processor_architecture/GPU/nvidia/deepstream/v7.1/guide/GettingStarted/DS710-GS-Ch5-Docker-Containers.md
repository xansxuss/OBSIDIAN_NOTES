---
title: DeepStream 7.1 Ch5 Docker 容器
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_docker_containers.html
author: NVIDIA
published:
created: 2026-11-23
description: DeepStream 7.1 在 x86 dGPU、ARM SBSA、Jetson 的 Docker 容器種類、執行指令、缺少的多媒體函式庫與自訂容器建置方式。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/GettingStarted
tags:
  - DeepStream
  - deepstream-7.1
  - Docker
  - NGC
  - Jetson
---

# DeepStream 7.1 Ch5 Docker 容器

## 概述

DS 7.1 為 **x86 dGPU、ARM dGPU（SBSA、GH100 等）、Jetson** 分別提供 Docker 容器，三者**互不相同**，必須選對平台的映像檔。

## 容器清單

### dGPU x86

| 容器 | 映像檔 | 內容 |
|------|--------|------|
| Triton devel | `nvcr.io/nvidia/deepstream:7.1-gc-triton-devel` | 完整 SDK + 開發環境（可建置 DS 應用與 Graph Composer） |
| Triton Inference Server | `nvcr.io/nvidia/deepstream:7.1-triton-multiarch` | Triton Server 及相依套件 + DS 開發環境 |
| Samples | `nvcr.io/nvidia/deepstream:7.1-samples-multiarch` | 執行期函式庫、GStreamer 插件、參考應用、範例串流/模型/設定 |

### dGPU ARM SBSA

| 容器 | 映像檔 | 內容 |
|------|--------|------|
| Triton Inference Server | `nvcr.io/nvidia/deepstream:7.1-triton-arm-sbsa` | Triton Server 及相依套件 + DS 開發環境 |

### Jetson（NGC 名稱：`deepstream-l4t`）

| 容器 | 映像檔 | 內容 |
|------|--------|------|
| Samples | `nvcr.io/nvidia/deepstream:7.1-samples-multiarch` | 執行期函式庫、插件、參考應用、範例 |
| Triton | `nvcr.io/nvidia/deepstream:7.1-triton-multiarch` | Samples 內容 + 開發函式庫 + Triton backend |

> `multiarch` 映像檔同時涵蓋 x86 與 Jetson（arm64）。

## 執行指令

```bash
export DISPLAY=:0
xhost +
docker run -it --rm --net=host --gpus all \
  -e DISPLAY=$DISPLAY --device /dev/snd \
  -v /tmp/.X11-unix/:/tmp/.X11-unix \
  <容器映像檔名稱>
```

| 參數 | 作用 |
|------|------|
| `-it` | 互動模式並附加終端機 |
| `--rm` | 結束後自動刪除容器 |
| `--net=host` | 共用主機網路 |
| `--gpus all` | 開放所有 GPU |
| `-e DISPLAY=$DISPLAY` | 傳入顯示環境變數 |
| `--device /dev/snd` | 開放音效裝置 |
| `-v /tmp/.X11-unix/...` | 掛載 X11 socket 以顯示畫面 |

## ⚠️ 缺少的多媒體函式庫

DS 7.1 容器**未包含**以下操作所需函式庫：
- 音訊資料解析
- CPU 解碼
- CPU 編碼

影響：含音軌的 MP4 等檔案可能無法正常處理。

解法：在容器內執行

```bash
/opt/nvidia/deepstream/deepstream/user_additional_install.sh
```

可依需求安裝 `gstreamer1.0-libav` 以及 good / bad / ugly 插件集。

`prepare_classification_test_video.sh` 需要 ffmpeg，且需重新安裝部分底層 codec 函式庫：

```bash
apt-get install --reinstall libflac8 libmp3lame0 libxvidcore4 ffmpeg
```

## 建置自訂容器

### dGPU / ARM

以 DS 7.1 映像檔為基底撰寫 Dockerfile：

```dockerfile
FROM nvcr.io/nvidia/deepstream:7.1-<容器類型>
COPY myapp /root/apps/myapp
# 執行期取得影像驅動函式庫（libnvidia-encode.so / libnvcuvid.so）
ENV NVIDIA_DRIVER_CAPABILITIES $NVIDIA_DRIVER_CAPABILITIES,video
```

更多細節參考 GitHub 上的 DeepStream Dockerfile Guide。

### Jetson

Jetson 容器**僅供部署，不支援在容器內開發**。兩種做法：
1. 在 Jetson 上原生編譯應用程式，再把執行檔加入 Docker 映像
2. 在 x86 工作站上產生 Jetson 容器（參考 NVIDIA Container Runtime for Jetson 文件「Building Jetson Containers on an x86 Workstation」）

### Jetson 最小化主機設定

用 JetPack 只燒錄 L4T BSP（取消勾選「Jetson SDK Components」），再以指令安裝：

```bash
sudo apt install docker.io nvidia-container nvidia-l4t-gstreamer nvidia-l4t-dla-compiler
sudo systemctl restart docker
```

## 相關筆記

- [[DS710-GS-Ch3-Installation]] — 安裝指南
- [[DS710-GS-Ch4-Quickstart]] — 快速啟動（含 Triton 容器指令）
- [[DS800-GS-Ch5-Docker-Containers]] — DS 8.0 Docker 容器（可對照）
