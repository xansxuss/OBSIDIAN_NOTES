---
title: DeepStream 6.4 Extensions Manual - UCX Extension
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/graphtools-docs/docs/text/ExtensionsManual/UcxExtension.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: GXF UCX擴充：以UCX把圖拆到多主機執行，UcxContext/Transmitter/Receiver/序列化元件參數、硬體需求與限制。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-6.4
  - GraphComposer
  - GXF-Extension
  - UCX
  - RDMA
---

# DeepStream 6.4 UCX Extension

- 讓每個 entity 可在**不同主機**執行
- 使用 UCX 的圖必須有一個 **`UcxContext`**；把一般 transmitter / receiver 換成 `UcxTransmitter` / `UcxReceiver`

## 需求

- NVIDIA **ConnectX-6 DX** NIC 以上
- MLNX_OFED 5.5+（容器：主機以 `mlnxofedinstall --all` 裝核心驅動；容器內 `--user-space-only`）
- UCX 1.13+，**需以 CUDA 編譯**：

```bash
./contrib/configure-release --prefix=/install/path --enable-examples \
    --with-java=no --with-cuda=/path/to/cuda --enable-mt
```

## 元件

| 元件 | 基底 | 參數 |
|------|------|------|
| `UcxContext` | NetworkContext | `serializer`（EntitySerializer）、`reconnect`（true）、`gpu_device` |
| `UcxTransmitter` | Transmitter | `capacity`、`policy`、`receiver_address`、`port`、`buffer`、`maximum_connection_retries`、`gpu_device` |
| `UcxReceiver` | Receiver | `capacity`（10）、`policy`（2）、`address`（0.0.0.0）、`port`（13337）、`buffer`、`gpu_device` |
| `UcxComponentSerializer` | ComponentSerializer | `allocator` —— 序列化 Timestamp、Tensor、VideoBuffer、AudioBuffer、整數 |
| `UcxEntitySerializer` | EntitySerializer | `component_serializers`、`verbose_warning`（true） |
| `UcxSerializationBuffer` | Endpoint | `allocator`、`buffer_size`（4096） |

- 傳輸使用 UCX **Active Message Rendezvous**
- `reconnect`：連線中斷時 receiver 等待新連線、transmitter 重送連線請求

## 限制

- 目前只能傳送**同一種記憶體**（host 或 device）的訊息（UCX 本身限制）
- 序列化資料只在**相同 endianness** 的裝置間有效

## 相關筆記

- [[DS640-EXT-36-NvDsUcxExt]] — DeepStream 層 UCX
- [[DS640-PG-Gst-nvdsucx]]
