---
title: "DeepStream 8.0 GrpcExtension"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/graphtools-docs/docs/text/ExtensionsManual/GrpcExtension.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: GXF gRPC extension：GrpcServer/GrpcClient 元件與參數
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ExtensionsManual
tags:
  - DeepStream
  - ExtensionsManual
  - gRPC
  - NVIDIA
---

以 gRPC 為基礎的通訊工具 extension。

## 元件

| 元件 | 基底 | 說明 | 參數 |
|---|---|---|---|
| `GrpcServer` | `IPCServer` | 以 gRPC 實作的 IPC 伺服器 | `port`（INT32，預設 50000）、`remote_access`（允許遠端客戶端，預設 false） |
| `GrpcClient` | `IPCClient` | 以 gRPC 實作的 IPC 客戶端 | `port`（預設 50000）、`server_ip_address`（預設 0.0.0.0）、`enable_health_check`（啟用 gRPC 內建健康檢查 stub，預設 false） |

相關：[[DS800-EXT-14-Http]]（HTTP 版本）。
