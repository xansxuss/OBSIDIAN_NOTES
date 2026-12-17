---
title: DeepStream 7.1 Graph Composer and GXF Containers
source: https://docs.nvidia.com/metropolis/deepstream/7.1/graphtools-docs/docs/text/GraphComposer_Containers.html
author: NVIDIA
published:
created: 2026-11-28
description: Graph Composer / GXF 相關 NGC 容器（7.1-samples-multiarch 執行環境、7.1-gc-triton-devel 開發環境）用途與啟動方式。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/GraphComposer
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - Docker
---

# DeepStream 7.1 Graph Composer 與 GXF 容器

| 映像 | 用途 | 內容 | 平台 |
|------|------|------|------|
| `nvcr.io/nvidia/deepstream:7.1-samples-multiarch` | GXF 應用**執行環境** | 所有外部相依；需依平台另裝 `graph_composer-runtime-4.1.0_*.deb` | x86、Jetson |
| `nvcr.io/nvidia/deepstream:7.1-gc-triton-devel` | GXF 應用**開發環境** | Graph Composer + DeepStream SDK | dGPU x86_64 |

## 前置需求

- Docker CE（完成 post-install，免 sudo）
- NVIDIA Container Toolkit
- NGC 帳號與 API key：

```bash
docker login nvcr.io      # 帳號 $oauthtoken，密碼為 API key
```

## 啟動

```bash
docker pull <container-name>
export DISPLAY=:0
xhost +
docker run -it --rm --net=host --gpus all -e DISPLAY=$DISPLAY \
  --device /dev/snd -v /tmp/.X11-unix/:/tmp/.X11-unix <container-name>
```

## 相關筆記

- [[DS710-GS-Ch5-Docker-Containers]]
- [[DS710-GC-02-Platforms]]
