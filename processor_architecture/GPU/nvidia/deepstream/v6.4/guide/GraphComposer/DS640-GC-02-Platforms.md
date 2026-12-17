---
title: DeepStream 6.4 Graph Composer Supported Platforms
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/graphtools-docs/docs/text/GraphComposer_Platforms.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: Graph Composer 3.1.0支援平台（x86 Ubuntu22.04/Jetson JetPack6.0/Windows10）、套件版本與安裝指令。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/GraphComposer
tags:
  - DeepStream
  - deepstream-6.4
  - GraphComposer
  - 安裝
---

# DeepStream 6.4 Graph Composer 支援平台

## 一、平台與版本

| 目標 | OS | Python | CUDA | 其他需求 | GPU |
|------|----|-------|------|---------|-----|
| x86_64 | Ubuntu 22.04 LTS | 3.10 | 12.2 | DeepStream 6.4（只有 DS extension 需要） | CUDA GPU |
| Jetson | Ubuntu 22.04 | 3.10 | 12.2 | JetPack 6.0、DeepStream 6.4 | iGPU |
| Windows 10 | — | — | — | 只有 Composer | CUDA GPU 或 iGPU |

## 二、套件（版本 3.1.0 / Registry 1.1.0）

| 套件 | 目標 | 內容 |
|------|------|------|
| `graph_composer-3.1.0_x86_64.deb` | x86_64 | Composer 3.1.0 + GXE 3.1.0 + Registry 1.1.0 |
| `graph_composer-3.1.0_arm64.deb` | Jetson | GXE 3.1.0 + Registry 1.1.0（僅NVIDIA Cloud，CUDA 12.2 aarch64變體） |
| `graph_composer_installer_3.1.0.exe` | Windows 10 | Composer 3.1.0 |

## 三、安裝

```bash
# x86_64
sudo dpkg -i graph_composer-3.1.0_x86_64.deb

# Jetson（arm64）
sudo dpkg -i graph_composer-3.1.0_arm64.deb
```

- 下載位置：NGC `gxf_and_gc` 資源頁（對應 3.1.0 版本）
- Windows：執行 `graph_composer_installer_3.1.0.exe`

## 四、開發容器（DS 6.4 專用 tag）

```bash
docker pull nvcr.io/nvidia/deepstream:6.4-gc-triton-devel
```

此容器內含整套 SDK 及建置 DeepStream 應用程式與 Graph Composer 的開發環境，並搭載 **Vulkan Validation Layers (v1.1.123)** 以支援 Graph Composer 執行。

```bash
xhost +
docker run --gpus all -it --rm --net=host --privileged \
  -v /tmp/.X11-unix:/tmp/.X11-unix -e DISPLAY=$DISPLAY \
  -w /opt/nvidia/deepstream/deepstream-6.4 \
  nvcr.io/nvidia/deepstream:6.4-gc-triton-devel
```

> `--privileged` 為執行 Graph Composer 於 `-devel` 容器內所必需。

## 相關筆記

- [[DS640-GC-01-Overview]]
- [[DS640-GC-03-App-Dev-Workflow]]
