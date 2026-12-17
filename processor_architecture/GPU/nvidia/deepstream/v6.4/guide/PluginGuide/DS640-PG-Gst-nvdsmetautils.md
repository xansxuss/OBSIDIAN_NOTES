---
title: DeepStream 6.4 插件指南 - Gst-nvdsmetautils
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_plugin_gst-nvdsmetautils.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: Gst-nvdsmetautils包含nvdsmetainsert/nvdsmetaextract兩插件，負責metadata序列化寫入與反序列化讀出。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-6.4
  - PluginGuide
  - nvdsmetautils
  - nvidia
---

# DeepStream 6.4 插件指南 - Gst-nvdsmetautils

## 功能概述

`gst-nvdsmetautils` 實際上包含**兩個獨立插件**：`nvdsmetainsert` 與 `nvdsmetaextract`，兩者互為一對，用於**序列化/反序列化 DeepStream metadata**，讓 metadata 可以附著在 buffer 上跨越管線中某些不保留 metadata 的環節（例如經過編碼、檔案寫入、或跨進程傳輸後再還原）。

### Gst-nvdsmetainsert

- **功能**：接收 `GstBuffer`，將輸入的 metadata **序列化**後，以 `NvDsUserMeta`（或 gst meta）形式附加回同一個 `GstBuffer` 上
- **輸入**：NVMM Gst Buffer
- **輸出**：原地（in place）附加序列化資料後的 NVMM Gst Buffer

| 屬性 | 說明 |
|---|---|
| `serialize-lib` | 指定要使用的序列化函式庫名稱（字串，預設為空），僅支援 dGPU 平台 |

### Gst-nvdsmetaextract

- **功能**：接收 `GstBuffer`，將其中序列化的資料**反序列化**，還原/更新為 gst meta 或既有的 `NvDsBatchMeta`
- **輸入**：含序列化 metadata 的 NVMM Gst Buffer

| 屬性 | 說明 |
|---|---|
| `deserialize-lib` | 指定要使用的反序列化函式庫名稱（字串，預設為空），僅支援 dGPU 平台 |

## 典型用途

常見於需要把 metadata 隨影像一起寫入檔案或透過網路傳輸、之後再於下游另一個管線還原的場景，例如搭配 [[DS640-PG-Gst-nvdsudpsink]] / [[DS640-PG-Gst-nvdsudpsrc]] 做跨主機傳輸時保留 AI 推論結果。

## 相關筆記

- [[DS640-PG-Gst-nvdsvideotemplate]] — 另一個以自訂函式庫掛載介面為基礎的範本插件
