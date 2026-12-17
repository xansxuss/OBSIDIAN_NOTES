---
title: DeepStream 6.4 GXF Internals
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/graphtools-docs/docs/text/GXF_Internals.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: GXF內部機制：codelet五階段生命週期、參數註冊、Greedy/MultiThread/Epoch scheduler、各種SchedulingTerm、訊息傳遞與Timestamp、BlockMemoryPool。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/GraphComposer
tags:
  - DeepStream
  - deepstream-6.4
  - GXF
  - Scheduler
  - Codelet
---

# DeepStream 6.4 GXF Internals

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

## 二、Scheduler

- entity 內的 codelet 依定義順序執行；**任一 codelet 失敗會停止所有 entity**
- 任一 scheduling term 變 **NEVER** → entity 被取消排程
- 狀態：`NEVER`、`READY`、`WAIT`、`WAIT_TIME`、`WAIT_EVENT`
- **Deadlock**：沒有 entity 處於 READY / WAIT_TIME / WAIT_EVENT

| Scheduler | 特性 | 參數 |
|-----------|------|------|
| **GreedyScheduler** | 單執行緒；`RealtimeClock` 即時、`ManualClock` 時間壓縮 | `clock`、`max_duration_ms`、`stop_on_deadlock` |
| **MultiThreadScheduler** | dispatcher 執行緒餵 worker pool；比 Greedy 省資源（不持續輪詢） | `clock`、`max_duration_ms`、`check_recess_period_ms`、`stop_on_deadlock`、`worker_thread_number` |
| **EpochScheduler** | 由外部執行緒呼叫 `runEpoch(float budget_ms)` | `clock` |

```yaml
name: scheduler
components:
- type: nvidia::gxf::MultiThreadScheduler
  parameters:
    max_duration_ms: 5000
    clock: misc/clock
    worker_thread_number: 5
    check_recess_period_ms: 3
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
| `BooleanSchedulingTerm` | true → READY、false → NEVER | `enable_tick` |
| `AsynchronousSchedulingTerm` | 外部非同步工作，免輪詢 | — |
| `DownstreamReceptiveSchedulingTerm` | 下游 receiver 可接收時 | `transmitter`、`min_size` |
| `TargetTimeSchedulingTerm` | 在指定時間點執行 | `clock` |
| `ExpiringMessageAvailableSchedulingTerm` | 批次達 `max_batch_size` 或首則超過 `max_delay_ns` | `receiver`、`max_batch_size`、`max_delay_ns`、`clock` |

```yaml
- type: nvidia::gxf::PeriodicSchedulingTerm
  parameters:
    recess_period: 50000000          # 50 ms
- type: nvidia::gxf::MessageAvailableSchedulingTerm
  parameters:
    receiver: tensors
    min_size: 4
```

## 四、訊息

- 每則發佈的訊息自動帶 `Timestamp` component（名稱 "timestamp"）：`acqtime`（擷取時間，自行設定）、`pubtime`（由 scheduler clock 設定）
- 建議：`tx.publish(entity, acqtime)`

```cpp
gxf_result_t PingTx::tick() {
  Expected<Entity> message = Entity::New(context());
  if (!message) return message.error();
  auto int_value = message.value().add<int32_t>("Integer");
  *int_value.value() = 9999;
  signal_->publish(message.value());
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

## 相關筆記

- [[DS640-GC-12-Component-Interfaces]]
- [[DS640-GC-10-Graph-Execution-Engine]]
