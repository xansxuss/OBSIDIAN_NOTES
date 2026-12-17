---
title: "DeepStream 8.0 UCX Extension"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/graphtools-docs/docs/text/ExtensionsManual/UcxExtension.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: GXF UCX extension：以 Unified Communication X 把計算圖拆分到多台主機，UcxContext/Transmitter/Receiver 元件與範例
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ExtensionsManual
tags:
  - DeepStream
  - ExtensionsManual
  - UCX
  - NVIDIA
---

UCX extension 利用 Unified Communication X（UCX）函式庫，把 GXF 的計算圖**拆分**到多台主機執行，可善用高速網路。例如把兩個 tensor generator 與一個 tensor comparator 拆到不同節點。使用 UCX 的每個圖都需要一個 `UcxContext` 元件，負責持有 UCP context、管理所有連線與資料。

限制：UCX 目前只支援同一種記憶體類型（主機或裝置）的訊息傳送，這是 UCX 本身的限制而非 extension。

## 需求

- NVIDIA ConnectX6-DX 或更新的網卡。
- Mellanox OFED（MLNX_OFED）5.5 或更新版本。在容器內安裝時：主機 OS 以 `--all` 旗標安裝核心驅動；容器內只以 `--user-space-only` 安裝使用者空間函式庫。
- UCX 1.13 或更新，必須**啟用 CUDA 支援編譯**，或使用內建 CUDA 的 UCX 套件。

## 元件

| 元件 | 基底 | 說明 |
|---|---|---|
| `UcxContext` | `NetworkContext` | 初始化 UCX context、執行 listener、處理連線請求與 `UcxReceiver` 的資料接收 |
| `UcxTransmitter` | `Transmitter` | entity 的傳送端；初始化時送出連線請求，建立連線後傳送序列化資料 |
| `UcxReceiver` | `Receiver` | 取代 entity 的 receiver；`UcxContext` 收到訊息標頭後路由到對應 receiver |
| `UcxComponentSerializer` | `ComponentSerializer` | 序列化 Timestamp、Tensor、Video Buffer、Audio Buffer 與整數元件 |
| `UcxEntitySerializer` | `EntitySerializer` | 序列化 entity |
| `UcxSerializationBuffer` | — | 序列化用緩衝 |

### 參數

| 元件 | 參數 | 說明 | 預設 |
|---|---|---|---|
| UcxContext | `serializer` | entity 序列化器，應使用 `UcxEntitySerializer` | — |
| | `reconnect` | 連線於執行中被關閉時重連（Receiver 端等待新連線請求，Transmitter 端送出新請求） | true |
| | GPU 裝置資源 | 選用的 `GPUDevice` | — |
| UcxTransmitter | `capacity` | 佇列容量 | — |
| | `policy` | 佇列策略：0 pop、1 reject、2 fault | — |
| | `receiver_address` / `port` | 要連線的接收端位址／port | — |
| | `buffer` | `UcxSerializationBuffer` | — |
| | `maximum_connection_retries` | 建立連線的最大重試次數 | — |
| | `gpu_device` | 選用 GPU 裝置 | — |
| UcxReceiver | `capacity` | 佇列容量 | 10 |
| | `policy` | 0 pop、1 reject、2 fault | 2 |
| | `address` / `port` | listener 位址／port | `0.0.0.0` / 13337 |
| | `buffer`、GPU 資源 | 序列化緩衝、選用 GPU | — |
| UcxComponentSerializer | `allocator` | tensor 元件的配置器 | — |
| UcxEntitySerializer | `component_serializers` | 元件序列化器清單 | — |
| | `verbose_warning` | 是否輸出詳細警告 | true |
| UcxSerializationBuffer | `allocator`、`buffer_size` | 配置器；緩衝大小（bytes） | 4096 |

## 範例：兩個子圖透過 UCX 連接

### 伺服器端（接收，`test_ping_rx.yaml`）

```yaml
name: rx
components:
- name: allocator
  type: nvidia::gxf::test::MockAllocator
- name: serialization_buffer
  type: nvidia::gxf::UcxSerializationBuffer
  parameters:
    allocator: allocator
- name: signal
  type: nvidia::gxf::UcxReceiver        # 以 UcxReceiver 取代一般 receiver
  parameters:
    address: 5.5.5.5                    # 本機監聽位址
    port: 13337
    buffer: serialization_buffer
- type: nvidia::gxf::MessageAvailableSchedulingTerm
  parameters: { receiver: signal, min_size: 1 }
- type: nvidia::gxf::PingRx
  parameters: { signal: signal }
- type: nvidia::gxf::CountSchedulingTerm
  parameters: { count: 10 }
---
name: ucx
components:
- name: allocator
  type: nvidia::gxf::test::MockAllocator
- name: component_serializer
  type: nvidia::gxf::UcxComponentSerializer
  parameters: { allocator: allocator }
- name: entity_serializer
  type: nvidia::gxf::UcxEntitySerializer
  parameters: { component_serializers: [ component_serializer ] }
- name: ucx_context
  type: nvidia::gxf::UcxContext
  parameters: { serializer: entity_serializer }
---
name: gpu_resource_entity_0
components:
- type: nvidia::gxf::GPUDevice
  name: gpu_resource_0
  parameters: { dev_id: 0 }
---
EntityGroups:
- name: entity_group_0
  target: [ "rx", "ucx", "gpu_resource_entity_0" ]
```

（完整檔案另含 `RealtimeClock` 與 `GreedyScheduler`，`stop_on_deadlock: False`、`max_duration_ms: 1000000`。）

### 客戶端（傳送，`test_ping_tx.yaml`）

與伺服器端結構相同，差別在於：

```yaml
- name: signal
  type: nvidia::gxf::UcxTransmitter     # 傳送端
  parameters:
    receiver_address: 5.5.5.5           # 要連線的伺服器位址
    port: 13337
    buffer: serialization_buffer
- type: nvidia::gxf::PingTx
  parameters: { signal: signal }
```

entity group 的 target 為 `tx`、`ucx`、`gpu_resource_entity_0`。

相關：[[DS800-EXT-37-NvDsUcx]]、[[DS800-EXT-08-Serialization]]。
