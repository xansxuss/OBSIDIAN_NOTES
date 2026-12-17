---
title: DeepStream 7.1 Networked Media Open Specifications (NMOS) in DeepStream
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_library_nvdsnmos.html
author: NVIDIA
published:
created: 2026-11-23
description: NvDsNmos 函式庫：支援 AMWA IS-04 / IS-05 與 ST 2110 SDP，前置需求（Avahi mDNS）與使用方式。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/KeyFeatures
tags:
  - DeepStream
  - deepstream-7.1
  - NMOS
  - ST2110
---

# DeepStream 7.1 NMOS in DeepStream

## 一、NvDsNmos 函式庫

- 提供 API 建立、銷毀並內部管理 DeepStream 應用的 **NMOS Node**
- 以 **AMWA IS-04** 自動探索並註冊到網路上的 NMOS Registry
- 提供 NMOS 事件 callback（如 Controller 的 **IS-05** Connection API 請求）→ 可用來以新的傳輸參數更新執行中的管線
- 支援未壓縮影像 / 音訊的 Sender 與 Receiver（**SMPTE ST 2110-20 / -30**）

## 二、支援規範（以 Sony nmos-cpp 實作）

| 規範 | 版本 |
|------|------|
| AMWA IS-04 NMOS Discovery and Registration | v1.3 |
| AMWA IS-05 NMOS Device Connection Management | v1.1 |
| SDP for SMPTE ST 2110-20 / ST 2110-30 | — |

## 三、前置需求

```bash
sudo apt-get install libavahi-compat-libdnssd-dev avahi-utils
# Avahi mDNS/DNS-SD daemon 必須執行中
avahi-browse -r _nmos-register._tcp     # 確認找得到 NMOS Registry
```

## 四、API

- 完整函式、結構與 callback 定義見 `nvdsnmos.h`（官方頁面未列出簽章）
- 函式庫原始碼：`sources/libs/nvdsnmos`
- 範例應用：[[DS710-SA-05-nmos]]

## 相關筆記

- [[DS710-SA-05-nmos]]
- [[DS710-PG-Gst-nvdsudpsrc]] / [[DS710-PG-Gst-nvdsudpsink]]
