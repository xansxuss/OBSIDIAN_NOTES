---
title: DeepStream 6.4 入門指南 Ch4 - Docker Containers
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_docker_containers.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: DeepStream 6.4 官方Docker容器說明：dGPU/Jetson容器差異、samples容器用途、自訂容器建置方式。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/GettingStarted
tags:
  - DeepStream
  - deepstream-6.4
  - GettingStarted
  - Docker
  - nvidia
---

# DeepStream 6.4 入門指南 Ch4 - Docker Containers

## 概觀

DeepStream 6.4 為 **dGPU** 與 **Jetson** 兩種平台分別提供官方 Docker 容器。需特別留意：**6.4 版容器不再內建**某些多媒體操作所需的函式庫，例如音訊資料解析（audio parsing）、CPU 解碼、CPU 編碼——這些功能若需要，須自行於容器內額外安裝。

與早期（DeepStream 3.0）版本不同，**dGPU 版 6.4 容器支援直接在容器內進行應用程式開發**，內含與 DeepStream 6.4 SDK 相同的建置工具與開發函式庫（不像 Jetson 容器僅限部署用途）。

## dGPU 容器種類

| 容器名稱 | 用途 |
|---|---|
| `deepstream:6.4-samples-multiarch` | 內含執行期函式庫、GStreamer 外掛、參考應用程式與範例串流/模型/設定檔，適合用來理解與探索 SDK 功能（Multi-Arch：同時支援 x86 + Jetson） |
| `deepstream:6.4-triton-multiarch` | 支援在參考應用程式（deepstream-app）中透過 Triton 進行推論 |
| `deepstream:6.4-gc-triton-devel` | x86 開發用容器，內含 Graph Composer 相關工具 |

拉取與執行範例：
```bash
docker pull nvcr.io/nvidia/deepstream:6.4-gc-triton-devel
xhost +
docker run --gpus all -it --rm --net=host --privileged \
  -v /tmp/.X11-unix:/tmp/.X11-unix -e DISPLAY=$DISPLAY \
  -w /opt/nvidia/deepstream/deepstream-6.4 \
  nvcr.io/nvidia/deepstream:6.4-gc-triton-devel
```

## Jetson 容器

Jetson 容器**僅限部署使用**，不支援在容器內進行 DeepStream 軟體開發——必須先在 Jetson 目標裝置上原生建置應用程式，再將編譯好的二進位檔加入容器映像。自 JetPack 4.2.1 起，NVIDIA Container Runtime for Jetson 讓 Jetson 裝置也能執行 GPU-enabled 容器。

## 自訂容器建置

官方提供範例 `Dockerfile`，可用 DeepStream tar 套件或 Debian 套件搭配對應的 TensorRT/cuDNN/CUDA 版本參數自行建置客製化容器（例如 `--build-arg TENSORRT_VERSION=... --build-arg CUDNN_VERSION=... --build-arg CUDA_VERSION=...`），詳細 Dockerfile 範本可參考官方倉庫（需確保建置目錄中已放置對應的 Dockerfile 與 DeepStream 安裝套件）。

## 相關筆記

- [[DS640-GS-Ch3-Quickstart]] — 方式四「Docker 容器」的前置安裝指南
- [[DS640-RN]] — DS 6.4 Release Notes（nvcr.io 認證相關說明）
- [[hw-decode-pipeline]] — 使用者跨dGPU/iGPU硬體解碼pipeline規劃，容器化部署為實務考量之一
