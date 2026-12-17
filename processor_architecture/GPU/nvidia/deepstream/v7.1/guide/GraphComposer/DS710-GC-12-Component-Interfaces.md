---
title: DeepStream 7.1 GXF Component Interfaces
source: https://docs.nvidia.com/metropolis/deepstream/7.1/graphtools-docs/docs/text/GXF_Component_Interfaces.html
author: NVIDIA
published:
created: 2026-11-28
description: GXF 核心 component 介面簽章：Codelet、Allocator、CudaAllocator、Receiver、Transmitter、System、Scheduler、SchedulingTerm、Router、Clock 與 Benchmark 元件。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/GraphComposer
tags:
  - DeepStream
  - deepstream-7.1
  - GXF
  - API
---

# DeepStream 7.1 GXF Component Interfaces

> 慣例：`*_abi` 為純虛擬 ABI 介面（回傳 `gxf_result_t`），無後綴版本為包裝後回傳 `Expected<T>` 的便利方法。

## Codelet

| 方法 | 說明 |
|------|------|
| `virtual gxf_result_t start()` | 第一次 tick 前的設定（取得資源） |
| `virtual gxf_result_t tick() = 0` | 主要工作 |
| `virtual gxf_result_t stop()` | 清理 start 的資源，可再次 start |
| `int64_t getExecutionTimestamp() const` | 本次 start/tick/stop 開始時間（ns） |
| `double getExecutionTime() const` | 同上（秒） |
| `double getDeltaTime() const` | 距上次執行秒數（start 時為 0） |
| `int64_t getExecutionCount() const` | 執行次數（start 時 0、第一次 tick 為 1） |
| `bool isFirstTick() const` | 是否為 start 後第一次 tick |
| `beforeStart(int64_t)` / `beforeTick(int64_t)` / `beforeStop()` | 由 EntityExecutor 在各階段前呼叫 |

## Allocator

- `MemoryStorageType`：`kHost`（pinned）、`kDevice`（GPU）、`kSystem`（heap）
- `AllocatorStage`：`kUninitialized`、`kInitializationInProgress`、`kInitialized`、`kDeinitializationInProgress`

```cpp
virtual gxf_result_t is_available_abi(uint64_t size) = 0;
virtual gxf_result_t allocate_abi(uint64_t size, int32_t type, void **pointer) = 0;
virtual gxf_result_t free_abi(void *pointer) = 0;
virtual uint64_t     block_size_abi() const = 0;
Expected<byte*> allocate(uint64_t size, MemoryStorageType type);
Expected<void>  free(byte *pointer);
const char *allocator_stage_str(AllocatorStage stage) const;
```

## CudaAllocator : Allocator（stream-ordered）

```cpp
virtual Expected<byte*> allocate(uint64_t size, cudaStream_t stream) = 0;   // 非同步，不同步 stream
virtual Expected<void>  free(void *pointer, cudaStream_t stream) = 0;
gxf_result_t allocate_async_abi(uint64_t size, void **pointer, cudaStream_t stream);
gxf_result_t free_async_abi(void *pointer, cudaStream_t stream);
Expected<size_t> get_pool_size(MemoryStorageType type) const;
```

## Receiver

| 方法 | 說明 |
|------|------|
| `receive_abi(gxf_uid_t*)` / `Expected<Entity> receive()` | 從主階段取下一個 entity |
| `back_size_abi()` / `back_size()` | 已到達但未進主階段的數量 |
| `peek_back_abi(uid*, idx)` / `peekBack(idx=0)` | 偷看後階段 |
| `sync_abi()` / `sync()` | 後階段移到主階段 |
| `sync_io_abi()` / `sync_io()` | 同步 I/O |
| `wait_abi()` / `wait()` | 等待到達 |
| `setTransmitter(Handle<Transmitter>)` | 連到 transmitter |

## Transmitter

| 方法 | 說明 |
|------|------|
| `publish_abi(uid)` / `publish(const Entity&)` | 發佈 |
| `publish(Entity&, const int64_t acq_timestamp)` | 帶擷取時間發佈 |
| `back_size_abi()` / `back_size()` | 已發佈未進主階段數量 |
| `sync_abi()` / `sync()` | 移到主階段 |
| `sync_io_abi()` / `sync_io()` | 同步 I/O |
| `pop_io_abi(uid*)` / `pop_io()` / `Expected<Entity> pop()` | 取出下一個 |

## System / Scheduler

```cpp
// System
virtual gxf_result_t schedule_abi(gxf_uid_t eid) = 0;
virtual gxf_result_t unschedule_abi(gxf_uid_t eid) = 0;
virtual gxf_result_t runAsync_abi() = 0;
virtual gxf_result_t stop_abi() = 0;
virtual gxf_result_t wait_abi() = 0;
Expected<void> event_notify_abi(gxf_uid_t eid, gxf_event_t event);
// 包裝：schedule / unschedule / runAsync / stop / wait / event_notify

// Scheduler : System
virtual gxf_result_t prepare_abi(EntityExecutor *executor) = 0;
```

## SchedulingTerm

```cpp
virtual gxf_result_t check_abi(int64_t timestamp, SchedulingConditionType *type,
                               int64_t *target_timestamp) const = 0;   // 回傳等待條件與目標時間
virtual gxf_result_t onExecute_abi(int64_t dt) = 0;                    // entity 執行後
virtual gxf_result_t update_state_abi(int64_t timestamp);
Expected<SchedulingCondition> check(int64_t timestamp);
Expected<void> onExecute(int64_t timestamp);
```

## Router

```cpp
virtual Expected<void> addRoutes(const Entity &entity) = 0;      // 新 entity 的 inbox/outbox 路由
virtual Expected<void> removeRoutes(const Entity &entity) = 0;
virtual Expected<void> syncInbox(const Entity &entity) = 0;      // 執行前
virtual Expected<void> wait(const Entity &entity);               // 等 inbox 有新訊息
virtual Expected<void> syncOutbox(const Entity &entity) = 0;     // 執行後
virtual Expected<void> setClock(Handle<Clock> clock) = 0;        // 更新 pubtime 用
virtual Expected<void> addNetworkContext(Handle<NetworkContext> context) = 0;
```

## Clock

```cpp
virtual double  time() const = 0;                    // 秒
virtual int64_t timestamp() const = 0;               // ns
virtual Expected<void> sleepFor(int64_t duration_ns) = 0;
virtual Expected<void> sleepUntil(int64_t target_ns) = 0;
```

## Benchmark

| 元件 | 方法 |
|------|------|
| BenchmarkController | 控制整體流程（未列方法） |
| BenchmarkPublisher | `getEntityBuffer()`、`getPublishedTimestamps()`、`getAsyncSchedulingterm()`、`setNumOfMessagesToPublish(uint64_t)`（0 = 無上限）、`clearRecordedTimestamps()` |
| BenchmarkSink | `begin()`、`end()`、`reset()`、`compute()`（回 `nlohmann::json`）、`conclude()`、`getReceivedTimestamps()`、`getPerformanceCalculators()`、`clearRecordedTimestamps()` |

> 官方頁面未列出基底 `Component` 介面。

## 相關筆記

- [[DS710-GC-09-GXF-Internals]]
