---
title: DeepStream 6.4 Extensions Manual - GrpcExtension
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/graphtools-docs/docs/text/ExtensionsManual/GrpcExtension.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: GXF gRPC擴充：GrpcServer/GrpcClient參數與健康檢查，作為IPC server/client。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-6.4
  - GraphComposer
  - GXF-Extension
  - gRPC
  - IPC
---

# DeepStream 6.4 GrpcExtension

## 元件

| 元件 | 基底 | 參數 |
|------|------|------|
| `GrpcServer` | IPCServer | `port`（INT32，50000）、`remote_access`（false） |
| `GrpcClient` | IPCClient | `port`（UINT32，50000）、`server_ip_address`（0.0.0.0）、`enable_health_check`（false，啟用內建健康檢查 stub） |

## 用途

- 分散式執行時 GraphWorker / GraphDriver 的 IPC 傳輸
- 搭配 [[DS640-EXT-03-StandardExtension]] 的 GraphWorker / GraphDriver 機制
