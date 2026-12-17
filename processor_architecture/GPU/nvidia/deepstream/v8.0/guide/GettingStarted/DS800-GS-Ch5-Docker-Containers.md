---
title: "DeepStream 8.0 — Getting Started Ch5：Docker Containers"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_docker_containers.html
author:
published:
created: 2026-11-20
description: DeepStream 8.0 各平台 Docker 容器清單、pull 指令與使用限制
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/GettingStarted
tags:
  - DeepStream
  - NVIDIA
  - Docker
  - 容器
  - Triton
  - Jetson
  - dGPU
---

## 容器總覽

DS 8.0 提供 dGPU（x86）、ARM SBSA 與 Jetson 三類容器，**各平台容器不通用**，需選擇正確映像。

與 DS 3.0 不同，dGPU 容器支援在容器內進行應用程式開發（含 build tools 與開發函式庫）。

---

## dGPU（x86）容器

| 容器 | Pull 指令 | 說明 |
|------|-----------|------|
| Triton Devel | `docker pull nvcr.io/nvidia/deepstream:8.0-gc-triton-devel` | 完整 SDK + Graph Composer 開發環境 |
| Triton Inference Server | `docker pull nvcr.io/nvidia/deepstream:8.0-triton-multiarch` | Triton Server + 開發環境 |
| Samples | `docker pull nvcr.io/nvidia/deepstream:8.0-samples-multiarch` | 執行時函式庫、GStreamer 插件、範例應用、範例串流/模型/設定 |

---

## dGPU ARM（GH200、GB200、SBSA）容器

| 容器 | Pull 指令 | 說明 |
|------|-----------|------|
| Triton Inference Server | `docker pull nvcr.io/nvidia/deepstream:8.0-triton-arm-sbsa` | Triton Server + 開發環境（僅支援 nv3dsink 顯示） |

---

## Jetson 容器

| 容器 | Pull 指令 | 說明 |
|------|-----------|------|
| Samples | `docker pull nvcr.io/nvidia/deepstream:8.0-samples-multiarch` | 執行時函式庫、GStreamer 插件、範例應用 |
| Triton | `docker pull nvcr.io/nvidia/deepstream:8.0-triton-multiarch` | Samples 內容 + 開發函式庫 + Triton backends |

> **注意**：Jetson 容器**僅供部署使用**，應用程式須在原生環境或 x86 工作站上編譯後加入映像，不支援容器內開發。

---

## NGC 認證

拉取映像前需完成 NGC 認證，詳見 DS 8.0 Release Notes 說明。

## 相關筆記

- [[Ch4-Quickstart]] — 容器啟動指令範例
- [[Ch3-Installation]] — 裸機安裝方式
