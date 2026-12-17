---
title: "DeepStream 8.0 Graph Composer 與 GXF 容器"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/graphtools-docs/docs/text/GraphComposer_Containers.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: dGPU 平台的 Graph Composer／GXF runtime 與 devel Docker 容器取得方式與執行指令
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/GraphComposer
tags:
  - DeepStream
  - GraphComposer
  - Docker
  - NVIDIA
---

dGPU（x86_64）平台提供 runtime 與 development 用的 Docker 容器，把所有相依套件封裝在內，方便開發／部署 GXF 應用。

## 前置條件

1. 安裝 `docker-ce`，並完成安裝後設定，使 docker 不需 `sudo` 即可執行。
2. 安裝 `nvidia-container-toolkit`。
3. 取得 NGC 帳號與 API key：到 NGC 的 Container 頁籤搜尋 **GXF**，出現「Sign in to access the PULL feature」提示 → 輸入 Email 登入或建立帳號 → 選擇 Organization/Team → Sign In。
4. 登入 NGC 映像倉庫：`docker login nvcr.io`，帳號 `$oauthtoken`，密碼為你的 NGC API key。

```bash
docker pull <容器名稱>               # 容器名稱見下表
export DISPLAY=:0
xhost +                              # 允許容器使用 X11 顯示
docker run -it --rm --net=host --gpus all -e DISPLAY=$DISPLAY --device /dev/snd \
  -v /tmp/.X11-unix/:/tmp/.X11-unix <容器名稱>
```

## 容器

| 容器 | 說明 | 拉取指令 |
|---|---|---|
| Multiarch（x86 與 Jetson） | 提供所有外部相依套件；需依平台另行安裝 `graph_composer-runtime-5.1.0_*.deb` | `docker pull nvcr.io/nvidia/deepstream:8.0-samples-multiarch` |
| Triton devel | 含 Graph Composer 與 DeepStream SDK，以及建置 GXF 應用的開發環境 | `docker pull nvcr.io/nvidia/deepstream:8.0-gc-triton-devel` |

相關：[[DS800-GC-06-Ext-Dev-Workflow]]、[[DS800-GC-10-Graph-Execution-Engine]]。
