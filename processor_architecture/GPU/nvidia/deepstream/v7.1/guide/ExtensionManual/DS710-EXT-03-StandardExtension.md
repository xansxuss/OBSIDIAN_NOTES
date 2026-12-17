---
title: DeepStream 7.1 Extensions Manual - StandardExtension
source: https://docs.nvidia.com/metropolis/deepstream/7.1/graphtools-docs/docs/text/ExtensionsManual/StandardExtension.html
author: NVIDIA
published:
created: 2026-11-28
description: GXF 標準擴充：介面、Clock、Transmitter/Receiver、所有 SchedulingTerm、Greedy/MultiThread/Epoch/EventBased Scheduler、記憶體池與常用 codelet。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - GXF-Extension
  - Scheduler
  - SchedulingTerm
---

# DeepStream 7.1 StandardExtension

## 中繼資料

| 欄位 | 值 |
|------|----|
| UUID | `8ec2d5d6-b5df-48bf-8dee-0252606fdd7e` |
| 版本 | 2.6.0 |

## 介面

| 介面 | 基底 | 說明 |
|------|------|------|
| Codelet | Component | 執行自訂程式 |
| Clock | Component | 提供時間 |
| System | Component | 參與應用執行週期 |
| Queue | Component | entity 佇列 |
| Router | — | 訊息進出路由 |
| Transmitter / Receiver | Queue | 發佈 / 接收 entity |
| Scheduler | System | 執行 codelet |
| SchedulingTerm | Component | 判斷 entity 是否可執行 |
| Allocator | Component | 記憶體配置 |
| Monitor | Component | 監看 entity 執行 |
| IPCServer / IPCClient | Component | 遠端請求的 server / client |
| ResourceBase | Component | 資源元件基底 |
| Controller | Component | entity 終止策略與行為狀態 |

## Clock

| 元件 | 參數 |
|------|------|
| `RealtimeClock` | `initial_time_offset`、`initial_time_scale`、`use_time_since_epoch` |
| `ManualClock` | `initial_timestamp`（ns） |
| `SyntheticClock` | `initial_timestamp`（預設 0）—— 注入模擬時間 |

## 路由與群組

`SystemGroup`、`MessageRouter`（傳給 receiver）、`NetworkRouter`（傳給遠端 receiver）、`RouterGroup`

## Transmitter / Receiver / Connection

| 元件 | 參數 |
|------|------|
| `DoubleBufferTransmitter` | `capacity`（1）、`policy`（2）：0 pop、1 reject、2 fault |
| `DoubleBufferReceiver` | 同上；新訊息先進 backstage |
| `Connection` | `source`（Transmitter）、`target`（Receiver） |

## Scheduling Terms

| Term | 參數 |
|------|------|
| `PeriodicSchedulingTerm` | `recess_period`（字串，可用 Hz / s / ms，無單位 = ns） |
| `CountSchedulingTerm` | `count` |
| `TargetTimeSchedulingTerm` | `clock`（每次 tick 後要設下次執行時間） |
| `DownstreamReceptiveSchedulingTerm` | `transmitter`、`min_size` |
| `MessageAvailableSchedulingTerm` | `receiver`、`min_size`、`front_stage_max_size` |
| `MultiMessageAvailableSchedulingTerm` | `receivers`、`min_size` |
| `ExpiringMessageAvailableSchedulingTerm` | `receiver`、`max_batch_size`、`max_delay_ns`、`clock` |
| `BooleanSchedulingTerm` | `enable_tick` |
| `BTSchedulingTerm` | `is_root` |
| `AsynchronousSchedulingTerm` | 無 |
| `MessageAvailableFrequencyThrottler` | `execution_frequency`、`receivers`、`sampling_mode`（SumOfAll / PerReceiver）、`min_sizes`、`min_sum` |
| `MemoryAvailableSchedulingTerm` | `allocator`、`min_bytes` 或 `min_blocks`（二擇一） |

## Scheduler

| 元件 | 參數 |
|------|------|
| `GreedyScheduler` | `clock`、`max_duration_ms`、`realtime`（已淘汰，改指定 clock）、`stop_on_deadlock` |
| `MultiThreadScheduler` | `clock`、`max_duration_ms`、`check_recession_perios_ms`（官方拼字）、`stop_on_deadlock`、`worker_thread_number`（1） |
| `EpochScheduler` | `clock` |
| `EventBasedScheduler` | `clock`、`max_duration_ms`、`stop_on_deadlock`（True）、`worker_thread_number`（1）、`thread_pool_allocation_auto`（True）、`stop_on_deadlock_timeout`（0，負值不停止） |

## 分散式執行

| 元件 | 參數 |
|------|------|
| `GraphWorker` | `server`（IPCServer）、`client`（IPCClient）、`graph-specs`（各 segment 的 app / parameter / manifest / severity）、`driver-reconnection-times` |
| `GraphDriver` | `server`、`client`、`connections`（segment 間 source → target） —— 協調 worker 並解析 UCX 位址 |

## 記憶體與資源

| 元件 | 參數 |
|------|------|
| `BlockMemoryPool` | `block_size`、`num_blocks`、`storage_type`（0 host、1 device、2 system）、`do_not_use_cuda_malloc_host`（True） |
| `UnboundedAllocator` | `do_not_use_cuda_malloc_host` |
| `ThreadPool` | `initial_size`（0）、`priority`（0 低 / 1 中 / 2 高） |
| `GPUDevice` | `dev_id`（0） |
| `CPUThread` | `pin_entity`（false） |

## 常用 Codelet

| Codelet | 參數 | 功能 |
|---------|------|------|
| `Forward` | `in`、`out` | 轉送 |
| `Broadcast` | `source`、`mode`（Broadcast / RoundRobin） | 一對多 |
| `Gather` | `sink`、`tick_source_limit` | 多對一 |
| `TensorCopier` | `allocator`、`mode`（0 → device、1 → pinned host、2 → system）、`receiver`、`transmitter` | host / device 複製 |
| `TimedThrottler` | `execution_clock`、`throttling_clock`、`receiver`、`transmitter`、`scheduling_term` | 依時間戳記發佈 |
| `Vault` | `source`、`max_waiting_count`、`drop_waiting` | 暫存 entity |
| `Synchronization` | `inputs`、`outputs`（數量相同） | 依 acqtime 同步多路 |

## 其他

| 元件 | 說明 |
|------|------|
| `Topic` | `topic_name`、`transmitters`、`receivers` |
| `Metric` | `aggregation_policy`（mean / min / max）、`lower_threshold`、`upper_threshold` |
| `JobStatistics` | `clock`、`codelet_statistics`、`json_file_path` |
| `Subgraph` | `location`（子圖 YAML） |
| `Tensor` / `Timestamp` / `MultiSourceTimestamp` / `EndOfStream` | 資料元件 |

另有 signed char、int、float、double、bool 等**基本型別元件**（只列 ID）。

## 相關筆記

- [[DS710-GC-09-GXF-Internals]]
