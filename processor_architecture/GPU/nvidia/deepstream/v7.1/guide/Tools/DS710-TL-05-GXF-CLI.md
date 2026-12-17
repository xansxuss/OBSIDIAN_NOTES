---
title: DeepStream 7.1 GXF Command Line Interface
source: https://docs.nvidia.com/metropolis/deepstream/7.1/graphtools-docs/docs/text/GraphComposer_gxf_CLI.html
author: NVIDIA
published:
created: 2026-11-28
description: gxf_cli：連到執行中 gxe 的 stat（監看統計）、config（執行期改參數）、dump（匯出 YAML）指令與 http / grpc 傳輸。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/Tools
tags:
  - DeepStream
  - deepstream-7.1
  - GXF
  - CLI
---

# DeepStream 7.1 GXF CLI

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

`dump` 範例輸出（entity `rx`，ID 8）：`signal`（DoubleBufferReceiver，capacity 1、policy 2）、MessageAvailableSchedulingTerm（min_size 1）、`ping_rx`（PingRx）、`step_count_rx`（StepCount，expected_count 100）。

## 前提

- 對象必須是**執行中**的 gxe / GXF 圖
- 預設 http 需圖內有 HTTP server 元件；`-t grpc` 需圖啟用 gRPC server（相關元件見 HttpExtension / GrpcExtension）
- `config` 的元件必須存在於執行中的圖

> 除 `dump` 外的範例依語法推論，官方頁面未列。

## 相關筆記

- [[DS710-GC-10-Graph-Execution-Engine]]
