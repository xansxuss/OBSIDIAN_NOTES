---
title: "DeepStream 8.0 GXF Stream Sync"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/graphtools-docs/docs/text/ExtensionsManual/StreamSync.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: GXF 串流同步 extension：GxfStreamSync 元件與 signaler/waiter 模式，在 CUDA 串流間無 CPU 等待地同步
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ExtensionsManual
tags:
  - DeepStream
  - ExtensionsManual
  - CUDA
  - NVIDIA
---

GXF Stream Sync 負責兩個 CUDA codelet 之間的同步，**不需要 CPU 等待**。兩個 CUDA codelet 相鄰時，先產生資料或觸發 CUDA kernel 的稱為 **signaler**，之後使用其結果的稱為 **waiter**。

## Signaler

在特定 CUDA stream 上提交完所有工作後，呼叫同步物件的 `signalSemaphore` API。GXF stream sync 內部以 fence 追蹤已提交工作的完成。

## Waiter

呼叫 `waitSemaphore`，並把自己的工作提交到 signaler 所用的同一個 CUDA stream（或另一個 stream）。等待由 GPU 非同步執行，直到 signaler 的工作完成。

## GxfStreamExtension（UUID `918e6ad7-8e1a-43aa-9b49-251d4b6072b0`，版本 0.5.0）

### nvidia::gxf::GxfStreamSync

持有可供 signaler 與 waiter 使用的同步物件（基底型別 `Component`）。

| 參數 | 說明 | 型別 |
|---|---|---|
| `signaler` | signaler 的類型 | INT32 |
| `waiter` | waiter 的類型 | INT32 |
| `signaler_device_id` | signaler 執行所在的裝置 ID | INT32 |
| `waiter_device_id` | waiter 執行所在的裝置 ID | INT32 |

## 工作流程

CUDA codelet 之間透過訊息（message）傳遞。

**Signaler 端**：

1. 把 StreamSync handle 加到訊息上，並取得該 handle。
2. 初始化 streamsync。
3. 依 signaler 與 waiter 配置同步物件。
4. 設定 signaler 與 waiter 的 CUDA stream。
5. 在 CUDA stream 上提交 signaler 的工作。
6. Signal Semaphore（非同步呼叫）。
7. 發布訊息。

**Waiter 端**：

1. 接收訊息並找出 streamsync handle。
2. Wait Semaphore（非同步呼叫）。
3. 在 CUDA stream 上提交 waiter 的工作；此時等待在 GPU 上非同步進行。

## 範例（YAML 摘要）

```yaml
---
name: global
components:
- name: cuda_dot_pool
  type: nvidia::gxf::BlockMemoryPool
  parameters: { storage_type: 1, block_size: 16384, num_blocks: 10 }   # 1 = CUDA 裝置記憶體
- name: stream_sync_cuda_to_cuda
  type: nvidia::gxf::StreamSync
  parameters:
    signaler: 1        # CUDA signaler
    waiter: 3          # CUDA waiter
---
name: stream_tensor_generator          # signaler：產生 tensor，並引用上面的 stream sync
components:
- name: cuda_out
  type: nvidia::gxf::DoubleBufferTransmitter
- name: generator
  type: nvidia::gxf::stream::test::StreamTensorGeneratorNew
  parameters: { cuda_tx: cuda_out, cuda_tensor_pool: global/cuda_pool, stream_sync: global/stream_sync_cuda_to_cuda }
- type: nvidia::gxf::DownstreamReceptiveSchedulingTerm
  parameters: { transmitter: cuda_out, min_size: 1 }
- type: nvidia::gxf::CountSchedulingTerm
  parameters: { count: 50 }
---
components:                            # 連接 generator → dotproduct
- type: nvidia::gxf::Connection
  parameters: { source: stream_tensor_generator/cuda_out, target: cuda_dotproduct/rx }
---
name: cuda_dotproduct                  # waiter：cuBLAS 點積
components:
- name: rx
  type: nvidia::gxf::DoubleBufferReceiver
  parameters: { capacity: 2 }
- name: tx
  type: nvidia::gxf::DoubleBufferTransmitter
- type: nvidia::gxf::MessageAvailableSchedulingTerm
  parameters: { receiver: rx, min_size: 1 }
- type: nvidia::gxf::DownstreamReceptiveSchedulingTerm
  parameters: { transmitter: tx, min_size: 1 }
- type: nvidia::gxf::stream::test::CublasDotProductNew
  parameters: { rx: rx, tx: tx, tensor_pool: global/cuda_dot_pool }
```

> [!NOTE]
> 官方範例中 `cuda_tensor_pool: global/cuda_pool` 所引用的名稱與同一份範例定義的 `cuda_dot_pool` 不一致，應是官方範例筆誤，實作時請以實際存在的元件名稱為準。

相關：[[DS800-EXT-02-Cuda]]。
