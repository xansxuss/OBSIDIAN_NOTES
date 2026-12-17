---
title: "DeepStream 8.0 StandardExtension"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/graphtools-docs/docs/text/ExtensionsManual/StandardExtension.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: GXF 標準 extension：Codelet/Clock/Scheduler/SchedulingTerm/記憶體/內建 codelet 等核心介面與元件，含 Python 綁定
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ExtensionsManual
tags:
  - DeepStream
  - ExtensionsManual
  - GXF
  - NVIDIA
---

GXF 核心中最常用的介面與元件（UUID `8ec2d5d6-b5df-48bf-8dee-0252606fdd7e`，版本 2.6.0）。

## 介面（Interfaces）

| 介面 | 說明 | 基底型別 |
|---|---|---|
| `Codelet` | 可執行自訂程式碼的元件 | Component |
| `Clock` | 提供時間的時鐘 | Component |
| `System` | 隨應用執行週期一起執行的系統 | Component |
| `Queue` | 儲存 entity 的佇列 | Component |
| `Router` | 把訊息送進／送出 entity 的路由 | — |
| `Transmitter` | 發布 entity | Queue |
| `Receiver` | 接收 entity | Queue |
| `Scheduler` | 簡單的輪詢式單執行緒排程器，用來執行 codelet | System |
| `SchedulingTerm` | 排程器判斷 entity 內 codelet 是否可執行的條件 | Component |
| `Allocator` | 記憶體配置與釋放 | Component |
| `Monitor` | 執行期間監控 entity | Component |
| `IPCServer` | 作為 API server 回應遠端請求 | Component |
| `IPCClient` | 作為 API client 發送遠端請求（IPCServer 的對應端） | Component |
| `ResourceBase` | 資源元件的基底型別 | Component |
| `Controller` | 控制 entity 的終止策略並追蹤行為狀態 | Component |

## 元件（Components）

### Clock（基底型別皆為 `Clock`）

| 元件 | 說明與參數 |
|---|---|
| `RealtimeClock` | 以系統 steady clock 為基礎的即時時鐘。`initial_time_offset`（FLOAT64）、`initial_time_scale`（FLOAT64）：手動改變 time scale 之前使用的初始值；`use_time_since_epoch`（BOOL）：為 true 時，`initialize()` 時的時鐘時間為 epoch 起算時間＋`initial_time_offset`，否則為 `initial_time_offset` |
| `ManualClock` | 以手動方式推進的時鐘。`initial_timestamp`（INT64，ns） |
| `SyntheticClock` | 用於注入模擬時間的時鐘。`initial_timestamp`（INT64，ns，預設 0） |

### System、Router 與佇列

| 元件 | 說明 |
|---|---|
| `SystemGroup` | 一組 System |
| `MessageRouter` | 把發送的訊息送到 receiver |
| `NetworkRouter` | 把發送的訊息送到遠端 receiver |
| `RouterGroup` | 一組 Router |
| `DoubleBufferTransmitter` | 雙緩衝佇列的 transmitter：訊息發布後先進入 backstage。參數 `capacity`（UINT64，預設 1）、`policy`（UINT64，預設 2；0＝pop 彈出最舊、1＝reject 拒絕、2＝fault 視為錯誤） |
| `DoubleBufferReceiver` | 雙緩衝佇列的 receiver：新訊息先進 backstage。參數同上 |
| `Connection` | 建立兩個元件之間的連線。`source`（Transmitter）、`target`（Receiver） |

### SchedulingTerm（基底型別皆為 `SchedulingTerm`）

| 元件 | 說明 | 參數 |
|---|---|---|
| `PeriodicSchedulingTerm` | entity 週期性執行 | `recess_period`（STRING，數字加選用單位）：再次允許執行前須經過的最短時間 |
| `CountSchedulingTerm` | 恰好執行指定次數 | `count`（INT64） |
| `TargetTimeSchedulingTerm` | 每次 tick 後須指定下次執行時間 | `clock`（Clock） |
| `DownstreamReceptiveSchedulingTerm` | 當某 transmitter 的下游 receiver 能接收新訊息時執行 | `transmitter`；`min_size`（下游 back buffer 至少有的空位數） |
| `MessageAvailableSchedulingTerm` | 輸入通道的訊息數達標時執行 | `receiver`、`min_size`；選用 `front_stage_max_size`：front stage 的訊息數不超過此值才允許執行（可搭配不清空輸入的 codelet） |
| `MultiMessageAvailableSchedulingTerm` | 多個 receiver 的訊息總數達標時執行 | `receivers`、`min_size` |
| `ExpiringMessageAvailableSchedulingTerm` | 等待指定數量訊息，但最多等指定時間 | `clock`、`receiver`、`max_batch_size`、`max_delay_ns`（自第一則訊息起最長等待時間） |
| `BooleanSchedulingTerm` | 布林 AND 條件，可動態控制 entity 執行 | `enable_tick`（BOOL，DYNAMIC） |
| `BTSchedulingTerm` | 控制行為樹 entity 的執行 | `is_root`（BOOL） |
| `AsynchronousSchedulingTerm` | 通知 entity 的執行依賴非同步事件 | — |
| `MessageAvailableFrequencyThrottler` | 以指定頻率執行，或在 receiver 內訊息數達標時提前執行 | `execution_frequency`、`receivers`、`sampling_mode`（`SumOfAll`、`PerReceiver`）；選用 `min_sizes`、`min_sum` |
| `MemoryAvailableSchedulingTerm` | 等到有足夠可用記憶體 | `allocator`；選用且互斥的 `min_bytes`、`min_blocks`（不支援 block 配置的 allocator 上，後者等同 `min_bytes`） |

### 分散式執行（見 [[DS800-GC-09-GXF-Internals]]）

| 元件 | 說明 | 參數 |
|---|---|---|
| `GraphWorker` | 管理一個或多個 graph segment 執行的 System：含事件執行緒、IPC server 與 IPC client | `server`（IPCServer，例如 `HttpServer`）、`client`（IPCClient，例如 `HttpIPCClient`）、`graph-specs`（字典：`{segment名稱: {app-path, parameter-path, manifest-path, severity}}`）、`driver-reconnection-times`（啟動時重連 GraphDriver 的次數，最後一次失敗就放棄執行） |
| `GraphDriver` | 協調 GraphWorker：(1) 監聽各 worker，(2) 登錄所有 worker 直到發現所有 segment，(3) 解析每對 segment 的連線位址，(4) 透過管理該 segment 的 worker 把結果位址送到目標 segment | `server`、`client`、`connections`（segment 連線字典，每項含 `source`、`target`，如 `ucx_upstream.tx.signal` → `ucx_downstream.rx.signal`） |

### 排程器（基底型別 `Scheduler`）

| 元件 | 說明 | 參數 |
|---|---|---|
| `GreedyScheduler` | 簡單的輪詢式單執行緒排程器 | `clock`（選用）、`max_duration_ms`（選用）、`realtime`（**已棄用**，改直接指定 clock）、`stop_on_deadlock` |
| `MultiThreadScheduler` | 多執行緒排程器，追求最大吞吐量 | `check_recession_perios_ms`（官方參數名稱的拼字如此）：entity 尚未就緒時最長等待時間（ms）；`clock`、`max_duration_ms`、`stop_on_deadlock`、`worker_thread_number`（預設 1） |
| `EpochScheduler` | 在外部管理的執行緒中執行負載 | `clock`（檢查最大時間預算，常用 `RealtimeClock`） |
| `EventBasedScheduler` | 多執行緒事件驅動排程器 | `clock`、`max_duration_ms`、`stop_on_deadlock`（預設 True）、`worker_thread_number`（預設 1）、`thread_pool_allocation_auto`（預設 True）、`stop_on_deadlock_timeout`（預設 0）、`pin_cores`（把 worker 執行緒固定到指定 CPU 核心，減少 context switch） |

`max_duration_ms` 未指定時，排程器會一直跑到所有工作完成；若有週期性 term，應用會無限執行。`stop_on_deadlock` 啟用時，當所有 entity 都處於等待狀態且沒有週期性 entity 能解除死結，排程器會停止；若排程條件可能被外部事件改變，應停用。

### 記憶體與資源

| 元件 | 說明 | 參數 |
|---|---|---|
| `BlockMemoryPool`（Allocator） | 提供最多固定數量、等大小的記憶體區塊；請求大小須能放進一個區塊，請求較少仍會發出完整區塊 | `block_size`（byte）、`num_blocks`（超過則配置失敗）、`storage_type`（`kHost`=0、`kDevice`=1、`kSystem`=2，預設 0）、`do_not_use_cuda_malloc_host`（預設 True：改用 `operator new` 而非 `cudaMallocHost` 配置主機記憶體） |
| `UnboundedAllocator`（Allocator） | 無上限的動態記憶體配置 | `do_not_use_cuda_malloc_host`（預設 True） |
| `ThreadPool`（ResourceBase） | 執行緒池 | `initial_size`（初始 worker 數，預設 0）、`priority`（0 低／1 中／2 高，預設 0） |
| `GPUDevice`（ResourceBase） | GPU 裝置資源 | `dev_id`（建立 CUDA stream 的裝置，預設 0） |
| `CPUThread` | CPU 執行緒設定 | `pin_entity`（是否把 cpu_core 固定給 worker 執行緒，預設 false） |

### 內建 codelet 與工具元件

| 元件 | 說明 | 參數 |
|---|---|---|
| `Forward`（Codelet） | 把 receiver 收到的訊息轉送到 transmitter | `in`、`out` |
| `Topic` | 把 transmitter／receiver 加入某個 topic | `topic_name`、`transmitters`、`receivers` |
| `Broadcast`（Codelet） | 輸入通道的訊息分送給所有 transmitter | `mode`（`Broadcast` 或 `RoundRobin`）、`source` |
| `Gather`（Codelet） | 任一輸入通道的訊息都發布到單一輸出通道 | `sink`、`tick_source_limit`（每次 tick 從每個來源最多取幾則，0＝不限） |
| `TensorCopier`（Codelet） | 在主機與裝置間複製 tensor | `receiver`、`transmitter`、`allocator`、`mode`：`kCopyToDevice`(0)、`kCopyToHost`(1，到 pinned 主機記憶體)、`kCopyToSystem`(2) |
| `TimedThrottler`（Codelet） | 依 entity 內時間戳限速發布 | `execution_clock`、`throttling_clock`、`receiver`、`transmitter`、`scheduling_term` |
| `Vault`（Codelet） | 安全儲存收到的 entity 供後續處理 | `source`、`max_waiting_count`（超過就停止從輸入佇列取訊息）、`drop_waiting`（等待太多時丟棄最舊的） |
| `Synchronization`（Codelet） | 依 `acq_time` 同步多個 receiver 的訊息 | `inputs`、`outputs`（數量必須相同） |
| `Subgraph` | 匯入 subgraph 的輔助元件 | `location`（subgraph 的 YAML 來源） |
| `Metric` | 收集、彙總並評估指標資料 | `aggregation_policy`（`mean`、`min`、`max`）、`lower_threshold`、`upper_threshold` |
| `JobStatistics` | 收集執行期統計 | `clock`、`codelet_statistics`（是否收集 codelet 效能統計）、`json_file_path`（輸出 json 檔） |
| `Tensor` | 持有單一 tensor | — |
| `Timestamp` | 保存訊息發布與取得的時間資訊 | — |
| `MultiSourceTimestamp` | 保存多個來源的時間戳 | — |
| `EndOfStream` | 代表串流結束通知 | — |

另外登錄了基本資料型別元件：`signed char`、`unsigned char`、`short int`、`short unsigned int`、`int`、`unsigned int`、`long int`、`long unsigned int`、`float`、`double`、`bool`（可作為訊息內的資料）。

### CUDA Green Context

| 元件 | 說明 | 參數 |
|---|---|---|
| `CudaGreenContext` | 持有並提供 `CUgreenCtx` 存取，由 `CudaGreenContextPool` 配置與回收 | `cuda_green_context_pool`、`index`（未指定用預設）、`nvtx_identifier`（供 profiling 與除錯） |
| `CudaGreenContextPool` | 單一裝置上指定數量的 CUDA green context，用於細粒度 GPU 資源分割 | `gpu_device`、`green_context_flags`（預設 `cudaStreamNonBlocking`）、`num_partitions`（預設 0）、`sms_per_partition`（每個分割的 SM 數，預設 [0]）、`min_sm_count`（預設 2）、`nvtx_identifier`（預設 "GreenContextPool"）、`default_context`（預設用最後一個分割） |

## Python Bindings（`gxf.std`）

標準 extension 元件的 Python 綁定，可用在 Python codelet（見 [[DS800-EXT-05-PythonCodelets]]）。

| 類別 | 方法／內容 |
|---|---|
| `Clock` | `time()`：目前時間（秒）；`timestamp()`：目前時間戳（ns） |
| `Receiver` | `receive()`（取下一個 entity，回傳 `gxf.std.Entity`）、`sync()`（把剛到達的 entity 移到 main stage）、`back_size()`、`size()`（main stage 內 entity 數）、`capacity()` |
| `Transmitter` | `publish(message, acqtime)`（message 為訊息 entity，acqtime 為取得時間，回傳字串：錯誤訊息或 Success）、`back_size()`、`size()`、`capacity()` |
| `PrimitiveType` | 列舉：`kCustom`、`kInt8`、`kUnsigned8`、`kInt16`、`kUnsigned16`、`kInt32`、`kUnsigned32`、`kInt64`、`kUnsigned64`、`kFloat32`、`kFloat64` |
| `Shape(dims)` | `rank()`（維度數）、`size()`（元素總數）、`dimension(index)` |
| `MemoryStorageType` | 列舉：`kHost`、`kDevice`（GPU）、`kSystem` |
| `Tensor` | `get_tensor_info()`（回傳 tuple：緩衝區指標、單一元素大小、dtype 字串、rank、各維大小、各維 stride）、`shape()`、`element_type()`、`storage_type()`、`reshape_custom(shape, element_type, bytes_per_element, strides, storage_type, allocator)`、`add_to_entity(entity, name)`、`get_from_entity(entity, name)`（沒有則 raise `value_error`）、`find_all_from_entity(entity)` |
| `Allocator` | `nvidia::gxf::Allocator` 的綁定，為 `Tensor.reshape_custom()` 配置裝置、主機或系統記憶體 |

```python
from gxf.std import Tensor, Shape, PrimitiveType, MemoryStorageType
# 在 codelet 內：用 allocator 為 tensor 配置 2x3 float32 的主機記憶體
tensor = Tensor.add_to_entity(message, "out")          # 把 tensor 掛到訊息 entity
tensor.reshape_custom(Shape([2, 3]), PrimitiveType.kFloat32, 4,
                      [12, 4],                          # 各維 stride（byte）
                      MemoryStorageType.kHost, allocator)
```

相關：[[DS800-EXT-02-Cuda]]、[[DS800-GC-09-GXF-Internals]]、[[DS800-GC-12-Component-Interfaces]]。
