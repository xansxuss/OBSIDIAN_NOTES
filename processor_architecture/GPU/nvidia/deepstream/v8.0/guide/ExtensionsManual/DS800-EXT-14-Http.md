---
title: "DeepStream 8.0 HttpExtension"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/graphtools-docs/docs/text/ExtensionsManual/HttpExtension.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: GXF HTTP extension：HttpServer/HttpIPCClient/CppRestHttpClient 元件與參數
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ExtensionsManual
tags:
  - DeepStream
  - ExtensionsManual
  - HTTP
  - NVIDIA
---

GXF 中 HTTP 協定相關元件。

## 介面

`nvidia::gxf::HttpClient`：基本 HTTP 客戶端介面，可搭配繼承自 `IPCServer` 的 HTTP 伺服器使用。

## 元件

| 元件 | 基底 | 說明 | 參數 |
|---|---|---|---|
| `HttpServer` | `IPCServer` | 輕量 HTTP API 伺服器 | `port`（INT32，預設 8000）、`remote_access`（允許遠端客戶端存取，預設 false） |
| `HttpIPCClient` | `IPCClient` | 以 HTTP 實作的 IPC 客戶端 | `port`（預設 50000）、`server_ip_address`（預設 0.0.0.0）、`use_https`（是否用 TLS，預設 false）、`content-type`（HTTP 的 content-type） |
| `CppRestHttpClient` | `HttpClient` | 輕量 HTTP 客戶端實作 | `server_ip_port`（伺服器 IP 與 port，預設空字串）、`use_https`（預設 false） |

相關：[[DS800-EXT-15-Grpc]]（gRPC 版本）。
