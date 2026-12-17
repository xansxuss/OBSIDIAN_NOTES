---
title: DeepStream 7.1 GXF Internals
source: https://docs.nvidia.com/metropolis/deepstream/7.1/graphtools-docs/docs/text/GXF_Internals.html
author: NVIDIA
published:
created: 2026-11-28
description: GXF 內部機制：codelet 五階段生命週期、參數註冊、Greedy/MultiThread/Epoch/EventBased scheduler、各種 SchedulingTerm、訊息傳遞與 Timestamp、BlockMemoryPool。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/GraphComposer
tags:
  - DeepStream
  - deepstream-7.1
  - GXF
  - Scheduler
  - Codelet
---

# DeepStream 7.1 GXF Internals

> ⚠️ 7.1 本頁拒絕自動擷取，依通用版「GXF Development Guide」與 7.1 搜尋摘要整理。7.1 目錄另含 EventBasedScheduler、Vector / YAML / File 參數、EntityGroup、Information Queries 等小節，未取得細節。

## 一、Codelet 生命週期

| 階段 | 用途 | 次數 |
|------|------|------|
| `initialize` | 輕量初始化（建立時） | **一次** |
| `start` | 重量初始化、配置執行所需資源 | 可多次 |
| `tick` | 被觸發（資料到達或時間）時執行工作 | 多次 |
| `stop` | 釋放 `start` 配置的資源 | 可多次 |
| `deinitialize` | 輕量反初始化（銷毀前） | **一次** |

```cpp
class HelloWorld : public Codelet {
 public:
  gxf_result_t start() override { return GXF_SUCCESS; }
  gxf_result_t tick() override {
    GXF_LOG_INFO("Hello World from GXF");
    return GXF_SUCCESS;
  }
  gxf_result_t stop() override { return GXF_SUCCESS; }

  gxf_result_t registerInterface(Registrar* registrar) override {
    Expected<void> result;
    result &= registrar->parameter(some_parameter_, "Some Parameter");
    return ToResultCode(result);
  }
  Parameter<Handle<Receiver>> some_parameter_;
};
```

File 範例：`initialize()` 設旗標 → `start()` 呼叫 `fopen` → `stop()` 呼叫 `fclose` → `deinitialize()` 清旗標。

## 二、Scheduler

- entity 內的 codelet 依定義順序執行；**任一 codelet 失敗會停止所有 entity**
- 任一 scheduling term 變 **NEVER** → entity 被取消排程
- 狀態：`NEVER`、`READY`、`WAIT`、`WAIT_TIME`、`WAIT_EVENT`
- **Deadlock**：沒有 entity 處於 READY / WAIT_TIME / WAIT_EVENT

| Scheduler | 特性 | 參數 |
|-----------|------|------|
| **GreedyScheduler** | 單執行緒；`RealtimeClock` 即時、`ManualClock` 時間壓縮 | `clock`、`max_duration_ms`、`stop_on_deadlock` |
| **MultiThreadScheduler** | dispatcher 執行緒餵 worker pool；另有執行緒處理非同步事件；比 Greedy 省資源（不持續輪詢） | `clock`、`max_duration_ms`、`check_recess_period_ms`、`stop_on_deadlock`、`worker_thread_number` |
| **EpochScheduler** | 由外部執行緒呼叫 `runEpoch(float budget_ms)`；≤0 每個 entity 跑一次；>0 跑到預算用完或無 ready（可能超時） | `clock` |
| **EventBasedScheduler** | 7.1 目錄列出，事件驅動 | — |

```yaml
name: scheduler
components:
- type: nvidia::gxf::MultiThreadScheduler
  parameters:
    max_duration_ms: 5000
    clock: misc/clock
    worker_thread_number: 5
    check_recess_period_ms: 3     # 官方範例拼成 check_recession_period_ms，注意
    stop_on_deadlock: false
---
name: misc
components:
- name: clock
  type: nvidia::gxf::RealtimeClock
```

## 三、Scheduling Terms

同一 entity 的所有 term 以 **AND** 合併，優先序：`NEVER > WAIT_EVENT > WAIT > WAIT_TIME > READY`

| Term | 行為 | 參數 |
|------|------|------|
| `PeriodicSchedulingTerm` | 週期執行（READY / WAIT_TIME） | `recess_period`（ns） |
| `CountSchedulingTerm` | 執行 count 次後 NEVER | `count` |
| `MessageAvailableSchedulingTerm` | receiver 至少 `min_size` 則訊息 | `receiver`、`min_size`、選填 `front_stage_max_size` |
| `MultiMessageAvailableSchedulingTerm` | 多個 receiver 訊息總數達 `min_size` | `receivers`、`min_size` |
| `BooleanSchedulingTerm` | true → READY、false → NEVER；`enable_tick()` / `disable_tick()` | `enable_tick` |
| `AsynchronousSchedulingTerm` | 外部非同步工作，免輪詢；狀態 READY / WAIT / EVENT_WAITING / EVENT_DONE / EVENT_NEVER，`setEventState()`；EVENT_DONE 觸發 `GxfEntityEventNotify` | — |
| `DownstreamReceptiveSchedulingTerm` | 下游 receiver 可接收時 | `transmitter`、`min_size` |
| `TargetTimeSchedulingTerm` | 在指定時間點執行 | `clock` |
| `ExpiringMessageAvailableSchedulingTerm` | 批次達 `max_batch_size` 或首則超過 `max_delay_ns` | `receiver`、`max_batch_size`、`max_delay_ns`、`clock` |
| `BTSchedulingTerm` | 行為樹 entity 與子節點 | `is_root` |

```yaml
- type: nvidia::gxf::PeriodicSchedulingTerm
  parameters:
    recess_period: 50000000          # 50 ms
- type: nvidia::gxf::MessageAvailableSchedulingTerm
  parameters:
    receiver: tensors
    min_size: 4
- name: target_st
  type: nvidia::gxf::ExpiringMessageAvailableSchedulingTerm
  parameters:
    receiver: signal
    max_batch_size: 5
    max_delay_ns: 10000000
    clock: misc/clock
```

## 四、訊息

- 每則發佈的訊息自動帶 `Timestamp` component（名稱 "timestamp"）：`acqtime`（擷取時間，自行設定）、`pubtime`（由 scheduler clock 設定）
- 建議：`tx.publish(entity, acqtime)`；舊的 `publish(entity)` + 手動加 Timestamp 將淘汰
- 收送都在 `tick()` 內

```cpp
gxf_result_t PingTx::tick() {
  Expected<Entity> message = Entity::New(context());
  if (!message) return message.error();
  auto int_value = message.value().add<int32_t>("Integer");
  *int_value.value() = 9999;
  signal_->publish(message.value());
  return GXF_SUCCESS;
}

gxf_result_t PingRx::tick() {
  auto message = signal_->receive();
  if (!message || message.value().is_null()) {
    return GXF_CONTRACT_MESSAGE_NOT_AVAILABLE;
  }
  auto rx_value = message->findAll<int32_t>();
  return GXF_SUCCESS;
}
```

## 五、記憶體

| `storage_type` | 類型 |
|----------------|------|
| 0 | Host page-locked（少用） |
| 1 | Device（GPU） |
| 2 | System（heap） |

```yaml
- name: cuda_device_memory_pool
  type: nvidia::gxf::BlockMemoryPool
  parameters:
    storage_type: 1
    block_size: 1024
    num_blocks: 5
```

pool 以參數傳給 codelet，例如 `cuda_tensor_pool: cuda_device_memory_pool`。

## 相關筆記

- [[DS710-GC-12-Component-Interfaces]]
- [[DS710-GC-10-Graph-Execution-Engine]]
