---
title: DeepStream 7.1 Extensions Manual - HttpExtension
source: https://docs.nvidia.com/metropolis/deepstream/7.1/graphtools-docs/docs/text/ExtensionsManual/HttpExtension.html
author: NVIDIA
published:
created: 2026-11-28
description: GXF HTTP 擴充：HttpServer（IPCServer）、HttpIPCClient、CppRestHttpClient 參數，供 gxf_cli 與遠端控制使用。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - GXF-Extension
  - HTTP
  - IPC
---

# DeepStream 7.1 HttpExtension

## 中繼資料

| 欄位 | 值 |
|------|----|
| UUID | `22a21c97-f20b-4c03-b277-6e6f52303328` |
| 版本 | 0.5.0 |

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
| HttpIPCClient | `content-type` | STRING | （官方預設值誤植為 0.0.0.0） | Content-Type |
| CppRestHttpClient | `server_ip_port` | STRING | "" | server IP:port |
| CppRestHttpClient | `use_https` | BOOL | false | TLS |

## 用途

- 圖內加入 `HttpServer` 後，[[DS710-TL-05-GXF-CLI]] 預設以 HTTP（`localhost:8000`）連線做 stat / config / dump
- `GraphWorker` / `GraphDriver` 透過 IPCServer / IPCClient 協作（見 [[DS710-EXT-03-StandardExtension]]）
