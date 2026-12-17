---
title: DeepStream 6.4 插件指南 - Gst-NvDsUcx
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_plugin_gst-nvdsucx.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: Gst-NvDsUcx(Alpha,DS6.1起,僅x86_64)基於UCX函式庫透過RDMA網路分散式傳輸管線資料，4種元素組合。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-6.4
  - PluginGuide
  - nvdsucx
  - nvidia
  - RDMA
---

# DeepStream 6.4 插件指南 - Gst-NvDsUcx

## 功能概述

`Gst-NvDsUcx`（**Alpha** 階段，自 **DS 6.1** 起支援，**僅支援 x86_64 平台**）是基於開源 **UCX（Unified Communication X，https://openucx.org）**函式庫的插件，讓 DeepStream 管線能透過 **RDMA（Remote Direct Memory Access）網路**把資料從一個管線/節點傳送到另一個管線/節點，藉此把**單一管線拆分到多個行程或多台伺服器上執行**。

> 編譯需求：UCX 函式庫需以支援 CUDA 方式編譯（`./contrib/configure-release --with-cuda=<cuda路徑> --enable-mt` 等）；若需傳輸額外 metadata，需搭配 [[DS640-PG-Gst-nvdsmetautils]] 提供的序列化函式庫。

## 四種元素與配對關係

插件提供 **4 個元素**，依「誰先啟動」配對：

| 配對 | 說明 |
|---|---|
| `nvdsucxserversink` ↔ `nvdsucxclientsrc` | **Sink 端先啟動** |
| `nvdsucxclientsink` ↔ `nvdsucxserversrc` | **Source 端先啟動** |

## 輸入格式

- NV12/RGBA（NVMM）Gst Buffer + `NvDsBatchMeta`（可選附加序列化 video `NvDsUserMeta`/Gst Meta）
- NVMM 或 RAW 音訊 Buffer + `NvDsBatchMeta`（可選附加序列化 audio metadata）
- 原始文字 Gst Buffer

## 主要 Gst 屬性（依元素類型而異）

| 屬性 | 適用元素類型 | 說明 |
|---|---|---|
| `addr` | Client端 | 要連接的伺服器 IP 位址 |
| `port` | Server/Client | 連接埠 |
| `buf-type` | 全部 | 緩衝類型：`nvdsucx-buf-video`、`nvdsucx-buf-nv-audio`、`nvdsucx-buf-raw-audio`、`nvdsucx-buf-text` |

## 典型應用場景（跨節點管線拆分）

```
# Node 1（Sink端）
... ! nvdsmetainsert serialize-lib=libnvds_video_metadata_serialization.so ! \
nvdsucxclientsink addr=192.168.100.1 port=4000 buf-type=nvdsucx-buf-video

# Node 2（Source端，nvdsucxserversrc接收後接 nvdsmetaextract 還原metadata）
```

## 相關筆記

- [[DS640-PG-Gst-nvdsmetautils]] — 提供本插件跨網路傳輸metadata所需的序列化/反序列化機制
- [[DS640-PG-Gst-nvdsudpsrc]] / [[DS640-PG-Gst-nvdsudpsink]] — 另一組基於Rivermax SDK的網路傳輸插件（適用於廣播級SMPTE場景，與UCX/RDMA用途不同）
