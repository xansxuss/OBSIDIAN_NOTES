---
title: DeepStream 6.4 Extensions Manual - NvDsUcxExt
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/ExtensionsManual/NvDsUcxExt.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: DeepStream UCX元件：NvDsUcxServerSink/ClientSrc等透過UCX(RDMA)傳送影像、音訊、文字與metadata。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-6.4
  - GraphComposer
  - GXF-Extension
  - UCX
  - nvdsucx
---

# DeepStream 6.4 NvDsUcxExt

> `Gst-nvdsucx` 在 6.4 為 **Alpha** 功能（見 [[DS640-PG-Gst-nvdsucx]]）。

## 元件（依 nvdsucx 插件）

| 元件 | 說明 |
|------|------|
| `NvDsUcxServerSink` | 以 **server** 身分透過 UCX 送出資料 |
| `NvDsUcxClientSink` | 以 **client** 身分送出 |
| `NvDsUcxServerSrc` | 以 server 身分接收 |
| `NvDsUcxClientSrc` | 以 client 身分接收 |

## 主要參數

| 參數 | 說明 |
|------|------|
| `addr` | 連線 / 監聽 IP |
| `port` | port |
| `buf-type` | 0 video、1 nv-audio、2 raw-audio、4 text |
| `width` / `height` / `num-buffers` 等 | 接收端 buffer 設定 |
| `sync` / `max-lateness` 等 | sink 通用屬性 |
| `in` / `out` | Handle |

- metadata 序列化需搭配 [[DS640-EXT-24-NvDsInferenceUtilsExt]] 的 `NvDsMetaSerialize` / `NvDsMetaDeserialize`
- 需 Mellanox NIC 與 UCX 環境，僅 x86

## 相關筆記

- [[DS640-PG-Gst-nvdsucx]]
- [[DS640-EXT-12-UcxExtension]]
