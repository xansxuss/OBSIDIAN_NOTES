---
title: DeepStream 6.4 Extensions Manual - HttpExtension
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/graphtools-docs/docs/text/ExtensionsManual/HttpExtension.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: GXF HTTP擴充：HttpServer(IPCServer)、HttpIPCClient、CppRestHttpClient參數，供gxf_cli與遠端控制使用。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-6.4
  - GraphComposer
  - GXF-Extension
  - HTTP
  - IPC
---

# DeepStream 6.4 HttpExtension

## 介面 / 元件

| 名稱 | 基底 | 說明 |
|------|------|------|
| `HttpClient`（介面） | Component | 搭配 IPCServer 型 HTTP server 的 client 介面 |
| `HttpServer` | IPCServer | 輕量 HTTP API server |
| `HttpIPCClient` | IPCClient | 以 HTTP 實作的 IPC client |
| `CppRestHttpClient` | HttpClient | 輕量 HTTP client |

## 參數

| 元件 | 參數 | 型別 | 預設 | 說明 |
|------|------|------|------|------|
| HttpServer | `port` | INT32 | 8000 | 監聽 port |
| HttpServer | `remote_access` | BOOL | false | 允許遠端存取 |
| HttpIPCClient | `port` | UINT32 | 50000 | server port |
| HttpIPCClient | `server_ip_address` | STRING | 0.0.0.0 | server IP |
| HttpIPCClient | `use_https` | BOOL | false | TLS |
| CppRestHttpClient | `server_ip_port` | STRING | "" | server IP:port |
| CppRestHttpClient | `use_https` | BOOL | false | TLS |

## 用途

- 圖內加入 `HttpServer` 後可用 HTTP（`localhost:8000`）連線做 stat / config / dump
- `GraphWorker` / `GraphDriver` 透過 IPCServer / IPCClient 協作（見 [[DS640-EXT-03-StandardExtension]]）
