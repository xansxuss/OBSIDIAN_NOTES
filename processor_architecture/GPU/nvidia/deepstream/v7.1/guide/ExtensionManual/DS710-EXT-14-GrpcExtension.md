---
title: DeepStream 7.1 Extensions Manual - GrpcExtension
source: https://docs.nvidia.com/metropolis/deepstream/7.1/graphtools-docs/docs/text/ExtensionsManual/GrpcExtension.html
author: NVIDIA
published:
created: 2026-11-28
description: GXF gRPC 擴充：GrpcServer / GrpcClient 參數與健康檢查，作為 IPC server / client。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - GXF-Extension
  - gRPC
  - IPC
---

# DeepStream 7.1 GrpcExtension

> ⚠️ 7.1 本頁拒絕自動擷取，依通用版與 7.1 搜尋摘要整理。

## 中繼資料

| 欄位 | 值 |
|------|----|
| UUID | `62e7335c-c555-47c9-a2d2-21991b7fd250` |
| 版本 | 0.5.0（通用版頁面） |

## 元件

| 元件 | 基底 | 參數 |
|------|------|------|
| `GrpcServer` | IPCServer | `port`（INT32，50000）、`remote_access`（false） |
| `GrpcClient` | IPCClient | `port`（UINT32，50000）、`server_ip_address`（0.0.0.0）、`enable_health_check`（false，啟用內建健康檢查 stub） |

## 用途

- `gxf_cli -t grpc` 需圖中啟用 GrpcServer（見 [[DS710-TL-05-GXF-CLI]]）
- 分散式執行時 GraphWorker / GraphDriver 的 IPC 傳輸
