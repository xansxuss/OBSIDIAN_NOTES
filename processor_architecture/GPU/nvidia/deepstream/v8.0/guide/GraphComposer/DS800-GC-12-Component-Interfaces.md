---
title: "DeepStream 8.0 GXF 元件介面"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/graphtools-docs/docs/text/GXF_Component_Interfaces.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: GXF 核心 C++ 元件介面：Codelet、Allocator/CudaAllocator、Receiver/Transmitter、System/Scheduler、SchedulingTerm、Router、Clock、Benchmark
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/GraphComposer
tags:
  - DeepStream
  - GraphComposer
  - GXF
  - Cpp
  - NVIDIA
---

本頁整理 GXF 核心元件介面（C++，命名空間 `nvidia::gxf`）。介面方法多半成對：`xxx_abi()` 是跨 ABI 邊界的純虛擬函式（回傳 `gxf_result_t`），`xxx()` 是包好的 `Expected<T>` 版本，開發時優先用後者。

## Codelet

可執行自訂程式碼的特殊元件；繼承並覆寫 `initialize()`、`start()`、`tick()`、`stop()`、`deinitialize()`（生命週期見 [[DS800-GC-09-GXF-Internals]]）。

| 成員 | 說明 |
|---|---|
| `virtual gxf_result_t start()` | 啟動階段呼叫，適合取得 tick 需要的資源 |
| `virtual gxf_result_t tick() = 0` | 需要做事時呼叫（收到事件或週期性），是主要工作函式 |
| `virtual gxf_result_t stop()` | 停止階段呼叫，適合清理 `start` 取得的資源 |
| `int64_t getExecutionTimestamp()` | 本次 start／tick／stop 開始時的時間戳（ns），函式執行期間不變 |
| `double getExecutionTime()` | 同上，單位為秒 |
| `double getDeltaTime()` | 與上次執行的時間差（秒）；`start` 期間為 0 |
| `int64_t getExecutionCount()` | 執行次數；start 時為 0，第一次 tick 為 1 |
| `bool isFirstTick()` | 是否為 `start` 後第一次 tick |
| `beforeStart(ts)` / `beforeTick(ts)` / `beforeStop()` | 由 EntityExecutor 在各階段前呼叫 |

## Allocator

| 型別／成員 | 說明 |
|---|---|
| `MemoryStorageType` | `kHost`（page-locked／pinned 主機記憶體）、`kDevice`（GPU 記憶體）、`kSystem`（heap） |
| `AllocatorStage` | `kUninitialized`、`kInitializationInProgress`、`kInitialized`、`kDeinitializationInProgress` |
| `is_available_abi(size)` | 能否提供指定大小的記憶體區塊 |
| `allocate_abi(size, type, void **pointer)` / `allocate(size, MemoryStorageType)` | 配置記憶體區塊（`Expected<byte*>`） |
| `free_abi(pointer)` / `free(byte*)` | 釋放先前配置的區塊 |
| `block_size_abi()` | allocator 的區塊大小 |
| `allocator_stage_str(stage)` | 階段轉字串 |

### CudaAllocator（繼承 Allocator）

以 stream-ordered（依 CUDA stream 排序）方式配置記憶體。

| 成員 | 說明 |
|---|---|
| `allocate(size, cudaStream_t)` / `free(pointer, cudaStream_t)` | 在指定 stream 上配置／釋放 |
| `allocate_async_abi(size, void **pointer, stream)` / `free_async_abi(pointer, stream)` | 非同步版本：配置後不同步該 stream |
| `get_pool_size(MemoryStorageType)` | 取得指定類型記憶體池的目前大小 |

## Receiver 與 Transmitter

Receiver 是接收 entity 的介面；Transmitter 是發布 entity 的介面。兩者都有「main stage」（可被 codelet 取用）與「back stage」（剛到達／剛發布、尚未同步）的概念。

**Receiver**

| 成員 | 說明 |
|---|---|
| `receive()` | 從 main stage 取出下一個 entity |
| `back_size()` | 剛到達但尚未進入 main stage 的 entity 數 |
| `peekBack(index = 0)` | 查看 back stage 指定位置的 entity |
| `sync()` | 把剛到達的 entity 移到 main stage |
| `sync_io()` / `wait()` | 同步 I/O／等待 entity 到達 |
| `setTransmitter(Handle<Transmitter>)` | 設定 transmitter 以建立連線 |

**Transmitter**

| 成員 | 說明 |
|---|---|
| `publish(const Entity&)` | 發布 entity |
| `publish(Entity&, acq_timestamp)` | 發布並指定取得時間戳（見 [[DS800-GC-09-GXF-Internals]] 的訊息說明） |
| `back_size()` | 已發布但尚未進入 main stage 的 entity 數 |
| `sync()` | 把已發布的 entity 移到 main stage |
| `sync_io()` / `pop_io()` | 同步 I/O／彈出下一個 entity |
| `pop()` | 彈出下一個 entity，回傳 `Expected<Entity>` |

## System 與 Scheduler

`System` 是隨應用執行週期一起執行的元件介面；`Scheduler` 繼承 `System`，用來建立可執行 codelet 的排程器。

| 成員 | 說明 |
|---|---|
| `schedule(entity)` / `unschedule(entity)` | 排程／取消排程 entity（`_abi` 版用 UID） |
| `runAsync()` | 非同步執行 |
| `stop()` | 停止 |
| `wait()` | 等待執行完成 |
| `event_notify(eid, event)` | 通知系統某 entity 發生事件 |
| `Scheduler::prepare_abi(EntityExecutor*)` | 提供 entity executor 給排程器做準備 |

## SchedulingTerm

排程器用它判斷 entity 內 codelet 是否就緒。

| 成員 | 說明 |
|---|---|
| `check(timestamp)`（`check_abi`） | 回傳排程條件（`SchedulingConditionType`）；若在等時間事件，會帶目標時間戳 |
| `onExecute(timestamp)` | entity 每次執行後呼叫 |
| `update_state_abi(timestamp)` | 檢查並更新 term 的狀態 |

## Router

負責把訊息送進／送出 entity。

| 成員 | 說明 |
|---|---|
| `addRoutes(entity)` / `removeRoutes(entity)` | entity 加入／移除系統時建立／清理 inbox、outbox 路由 |
| `syncInbox(entity)` | entity 被排程時同步其 inbox，準備好新訊息 |
| `wait(entity)` | 等到 entity 的 inbox 有新訊息 |
| `syncOutbox(entity)` | 成功執行後同步 outbox |
| `setClock(Handle<Clock>)` | 設定發布訊息時更新 `pubtime` 所用的 clock |
| `addNetworkContext(Handle<NetworkContext>)` | 設定網路 router 用的 network context |

## Clock

| 成員 | 說明 |
|---|---|
| `time()` | 目前時間（秒） |
| `timestamp()` | 目前時間戳（ns） |
| `sleepFor(duration_ns)` | 等待指定時間長度 |
| `sleepUntil(target_ns)` | 等到指定目標時間 |

## Benchmark（`nvidia::gxf::benchmark`）

- **BenchmarkController**：掌管整個 benchmark 流程。
- **BenchmarkPublisher**：發布已緩衝的 benchmark 訊息。常用方法：`getEntityBuffer()`、`getPublishedTimestamps()`、`getAsyncSchedulingterm()`、`setNumOfMessagesToPublish(n)`（0 表示不限）、`clearRecordedTimestamps()`（重設狀態以便下一輪 benchmark）。
- **BenchmarkSink**：記錄訊息到達的時間戳。方法：`begin()` / `end()`（標示一輪開始／結束）、`reset()`、`compute()`（依記錄的時間戳計算效能結果）、`conclude()`（彙整結果為 JSON）、`getReceivedTimestamps()`、`getPerformanceCalculators()`、`clearRecordedTimestamps()`。

相關：[[DS800-GC-13-App-Cpp-APIs]]、[[DS800-GC-15-Core-Cpp-APIs]]。
