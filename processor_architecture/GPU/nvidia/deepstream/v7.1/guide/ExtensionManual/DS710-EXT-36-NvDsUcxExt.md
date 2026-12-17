---
title: DeepStream 7.1 Extensions Manual - NvDsUcxExt
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/ExtensionsManual/NvDsUcxExt.html
author: NVIDIA
published:
created: 2026-11-28
description: DeepStream UCX 元件：NvDsUcxServerSink / ClientSrc 等透過 UCX（RDMA）傳送影像、音訊、文字與 metadata。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - GXF-Extension
  - UCX
  - nvdsucx
---

# DeepStream 7.1 NvDsUcxExt

> ⚠️ 7.1 本頁拒絕自動擷取，依 7.1 搜尋摘要與舊版同章節整理，參數不完整。

## 中繼資料

| 欄位 | 值 |
|------|----|
| UUID | `4ee6215d-cb14-41e8-a266-5c45f4f9ffd4` |
| 版本 | 0.6.0 |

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

- metadata 序列化需搭配 [[DS710-EXT-24-NvDsInferenceUtilsExt]] 的 `NvDsMetaSerialize` / `NvDsMetaDeserialize`（參考圖 deepstream-ucx-test2）
- 需 Mellanox NIC 與 UCX 環境，參考圖**僅 x86**

## 相關筆記

- [[DS710-PG-Gst-nvdsucx]]
- [[DS710-EXT-12-UcxExtension]]
