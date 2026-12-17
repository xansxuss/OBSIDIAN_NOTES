---
title: DeepStream 6.4 GXF Command Line Interface
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/graphtools-docs/docs/text/GraphComposer_gxf_CLI.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: gxf_cli：連到執行中gxe的stat(監看統計)、config(執行期改參數)、dump(匯出YAML)指令與http/grpc傳輸。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/Tools
tags:
  - DeepStream
  - deepstream-6.4
  - GXF
  - CLI
---

# DeepStream 6.4 GXF CLI

```bash
gxf_cli --help | --version
gxf_cli [-s SERVER] [-t TRANSPORT] <command> [args]
```

| 全域選項 | 預設 | 說明 |
|---------|------|------|
| `-s/--server` | `localhost:8000` | server 位址 |
| `-t/--transport` | `http` | 可改 `grpc` |

## 指令

| 指令 | 語法 | 用途 |
|------|------|------|
| `stat` | `gxf_cli stat [-u UID] target` | 持續監看 gxe 統計；`target` = `entity` / `codelet` / `event` / `term` |
| `config` | `gxf_cli config cid key value` | 執行期改參數；`cid` 為 UID 或 `entity_name/component_name`；`value` 為 JSON |
| `dump` | `gxf_cli dump [-u UID]` | 以可解析 YAML 匯出 entity |

```bash
gxf_cli stat entity
gxf_cli stat codelet -u 8
gxf_cli config rx/signal capacity 2
gxf_cli dump -u 8
gxf_cli -t grpc -s 192.168.1.10:50051 dump
```

## 前提

- 對象必須是**執行中**的 gxe / GXF 圖
- 預設 http 需圖內有 HTTP server 元件；`-t grpc` 需圖啟用 gRPC server（相關元件見 [[DS640-EXT-13-HttpExtension]] / [[DS640-EXT-14-GrpcExtension]]）
- `config` 的元件必須存在於執行中的圖

## 相關筆記

- [[DS640-GC-10-Graph-Execution-Engine]]
