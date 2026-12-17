---
title: "DeepStream 8.0 GXF 內部機制"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/graphtools-docs/docs/text/GXF_Internals.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: GXF 內部機制：Codelet 生命週期、四種排程器與 SchedulingTerm、訊息、記憶體（BlockMemoryPool/StreamOrderedAllocator/RMM）、分散式執行（GraphWorker/GraphDriver）與日誌
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/GraphComposer
tags:
  - DeepStream
  - GraphComposer
  - GXF
  - Scheduler
  - NVIDIA
---

本節介紹 GXF 的基本構件。應用開發的核心是 Codelet，因此先理解其生命週期。

## Codelet 的生命週期

| 階段 | 說明 | 呼叫次數 |
|---|---|---|
| `initialize` | 輕量初始化，codelet 首次建立時直接呼叫 | 一生一次 |
| `deinitialize` | 輕量反初始化，銷毀前呼叫 | 一生一次 |
| `start` | 重量初始化，配置執行所需資源 | 可多次（依排程器定義的順序） |
| `stop` | 重量反初始化，釋放 `start` 配置的資源 | 可多次 |
| `tick` | codelet 被觸發時呼叫（資料到達或時間觸發） | 通常很多次 |

```cpp
class File : public Codelet {
 public:
  gxf_result_t initialize() { access_file_ = true; return GXF_SUCCESS; }   // 輕量：只設旗標
  gxf_result_t start() override {                                          // 重量：開檔
    if (access_file_) {
      file_ = fopen("Some File Name", "r");
      if (file_ == nullptr) { GXF_LOG_ERROR("%s", strerror(errno)); return Unexpected{GXF_FAILURE}; }
    }
    return GXF_SUCCESS;
  }
  gxf_result_t tick() override { /* 檔案操作 */ return GXF_SUCCESS; }
  gxf_result_t stop() override {                                           // 關檔並清空指標
    if (fclose(file_) != 0) { GXF_LOG_ERROR("%s", strerror(errno)); return Unexpected{GXF_FAILURE}; }
    file_ = nullptr; return GXF_SUCCESS;
  }
  gxf_result_t deinitialize() override { access_file_ = false; return GXF_SUCCESS; }
  gxf_result_t registerInterface(Registrar* registrar) override {          // 登錄參數
    Expected<void> result;
    result &= registrar->parameter(some_parameter_, "Some Parameter");
    return ToResultCode(result);
  }
  Parameter<Handle<Receiver>> some_parameter_;
  bool access_file_{false};
  std::FILE* file_;
};
```

最簡單的 codelet（`HelloWorld`）只需在 `tick()` 內呼叫 `GXF_LOG_INFO("Hello World from GXF")`。

## GXF 排程器（Scheduler）

圖中 entity 的執行由排程器與 entity 上的 scheduling term 決定。排程器透過 `nvidia::gxf::System::runAsync_abi()` 開始執行，直到滿足結束條件。Scheduling term 描述 entity 的執行就緒狀態，一個 entity 可有多個。

| `SchedulingConditionType` | 說明 |
|---|---|
| NEVER | entity 不會再執行 |
| READY | 已就緒可執行 |
| WAIT | 未來可能執行 |
| WAIT_TIME | 指定時間後就緒 |
| WAIT_EVENT | 等待時間未知的非同步事件 |

死結（deadlock）定義：沒有任何 entity 處於 READY、WAIT_TIME 或 WAIT_EVENT（即沒有能保證未來會執行者）。

### 四種排程器

| 排程器 | 特性 |
|---|---|
| `GreedyScheduler` | 單執行緒，貪婪地檢查 scheduling term；適合簡單情境、可預測，但輪詢負擔較大 |
| `MultiThreadScheduler` | dispatcher 執行緒檢查並派送 entity 給 worker；WAIT_EVENT 的 entity 移到佇列等事件通知；比 Greedy 省資源，不必不斷輪詢 |
| `EventBasedScheduler` | 以事件驅動維護 READY／WAIT_TIME、WAIT_EVENT 等佇列；適合大型複雜應用 |
| `EpochScheduler` | 在外部管理的執行緒中執行負載，每次執行稱為一個 Epoch；以 `runEpoch(float budget_ms)` 指定預算並執行 |

參數對照：

| 參數 | Greedy | MultiThread | EventBased | Epoch |
|---|---|---|---|---|
| `clock`（RealtimeClock 或 ManualClock） | ✓ | ✓ | ✓ | ✓ |
| `max_duration_ms`（未指定則做完所有工作；有週期性 term 則應用不會自行結束） | ✓ | ✓ | ✓ | |
| `stop_on_deadlock`（停用則 Greedy 會持續輪詢等待中的 entity） | ✓ | ✓ | ✓ | |
| `check_recess_period_ms`（再次檢查 entity 前的睡眠時間） | | ✓ | | |
| `worker_thread_number` | | ✓ | ✓ | |
| `thread_pool_allocation_auto`（啟用則只建一個 thread pool，否則需列舉 pool 與優先權） | | | ✓ | |
| `stop_on_deadlock_timeout`（等待此時間；期間有新工作會重設；負值表示不因死結停止） | | | ✓ | |

```yaml
name: scheduler
components:
- type: nvidia::gxf::GreedyScheduler
  parameters:
    max_duration_ms: 3000
    clock: misc/clock          # 以「entity名/component名」引用另一 entity 的元件
    stop_on_deadlock: true
---
name: misc
components:
- name: clock
  type: nvidia::gxf::ManualClock
```

MultiThread 與 EventBased 的設定寫法類似，換成對應的 `type` 與 `worker_thread_number` 等參數，clock 常用 `RealtimeClock`。

## SchedulingTerm

Scheduling term 向排程器表達 entity 何時就緒。

| Term | 作用 |
|---|---|
| `PeriodicSchedulingTerm` | 每隔 `recess_period`（ns）就緒 |
| `CountSchedulingTerm` | 執行 `count` 次後變 NEVER |
| `MessageAvailableSchedulingTerm` | 指定 `receiver` 佇列至少有 `min_size` 則訊息時執行 |
| `MultiMessageAvailableSchedulingTerm` | 多個 `receivers` 合計至少 `min_size` 則時執行 |
| `BooleanSchedulingTerm` | `enable_tick` 為 true 時執行 |
| `AsynchronousSchedulingTerm` | 配合 entity 外部的非同步事件；狀態以 `setEventState` 更新 |
| `DownstreamReceptiveSchedulingTerm` | 指定 `transmitter` 的下游 receiver 能接受新訊息（`min_size`）時執行 |
| `TargetTimeSchedulingTerm` | 在使用者指定的時間戳（依所給 clock）執行 |
| `ExpiringMessageAvailableSchedulingTerm` | 佇列訊息數超過 `max_batch_size`，或第一則訊息已延遲 `max_delay_ns` 時執行 |
| `MessageAvailableFrequencyThrottler` | 維持最低執行頻率（`execution_frequency`），任一 receiver 有訊息也會就緒 |
| `MemoryAvailableSchedulingTerm` | 等到 allocator 有足夠 block（`min_blocks`、`min_bytes`），可迫使 codelet 等待下游歸還 buffer |
| `BTSchedulingTerm` | 行為樹（Behavior Tree）中排程根 entity 與其子 entity |
| `CudaStreamSchedulingTerm` | 在指定 CUDA stream 工作完成後（以 host callback）通知資料可用 |
| `CudaEventSchedulingTerm` | 以 CUDA event 輪詢該 stream 完成 |

`AsynchronousEventState`：READY（首次 tick 待處理）、WAIT（尚未對非同步服務送請求）、EVENT_WAITING（已送請求，等完成通知）、EVENT_DONE（可 tick）、EVENT_NEVER（不再 tick）。

```yaml
- type: nvidia::gxf::MessageAvailableSchedulingTerm   # 至少 4 則才執行
  parameters: { receiver: tensors, min_size: 4 }
- type: nvidia::gxf::ExpiringMessageAvailableSchedulingTerm
  parameters: { receiver: signal, max_batch_size: 5, max_delay_ns: 10000000, clock: misc/clock }
- type: nvidia::gxf::MessageAvailableFrequencyThrottler
  parameters: { receivers: [receiver_0, receiver_1], execution_frequency: 100Hz, min_sum: 1, sampling_mode: SumOfAll }
- type: nvidia::gxf::MemoryAvailableSchedulingTerm
  parameters: { allocator: allocator, min_bytes: 256, min_blocks: 1024 }
```

### 組合多個 SchedulingTerm

多個 term 以 **AND** 組合：全部就緒 entity 才會執行。例如同時用 `CountSchedulingTerm`（count: 100）與 `DownstreamReceptiveSchedulingTerm`（transmitter: integers），表示最多執行 100 次，且每次下游都能接收。

CUDA 生產者 codelet 可把工作排入 CUDA stream 而不等待完成，消費者用上述 CUDA scheduling term 等待資料可用（可與 `MessageAvailableSchedulingTerm` 並用）。

## 連線拓撲（Connection Topologies）

- **1:1**：單一 transmitter 接單一 receiver，codelet 參數為 `Handle<Transmitter>`／`Handle<Receiver>`。
- **1:m**：一個 transmitter 對多個 receiver（亦可改用多個 1:1 連線，此時接收端 codelet 要用 `std::vector<Handle<Receiver>>` 參數）。

## 訊息（Messages）

Codelet 之間以訊息通訊；訊息是一個 entity，於 `tick()` 內透過 Transmitter 發送、Receiver 接收。訊息帶有 `Timestamp` component（見 `gxf/std/timestamp.hpp`）：

- `acqtime`：訊息被取得的時間（如相機擷取影像時的驅動時間），需由發布者提供。
- `pubtime`：由節點發布的時間，會自動以排程器 clock 更新。

發布方式：`tx.publish(Entity message)`（自己加名為 "timestamp" 的 Timestamp 並設 `acqtime`，`pubtime` 設 0），或 `tx.publish(Entity message, int64_t acqtime)`（自動加 Timestamp）。

```cpp
gxf_result_t PingTx::tick() {                       // 發送端
  Expected<Entity> message = Entity::New(context());
  if (!message) { GXF_LOG_ERROR("Failure creating message entity."); return message.error(); }
  auto int_value = message.value().add<int32_t>("Integer");   // 在訊息上掛一個 int32 元件
  *int_value.value() = 9999;
  auto result = signal_->publish(message.value());
  return ToResultCode(message);
}
gxf_result_t PingRx::tick() {                       // 接收端
  auto message = signal_->receive();
  if (!message || message.value().is_null()) return GXF_CONTRACT_MESSAGE_NOT_AVAILABLE;  // 沒訊息
  auto rx_value = message->findAll<int32_t>();
  GXF_LOG_INFO("Message Received: rx_value = %d", *(rx_value->at(0).value()));
  return GXF_SUCCESS;
}
```

## 記憶體管理

GXF 提供三種記憶體：System（系統記憶體）、Host（page-locked、裝置可存取；過量 `cudaMallocHost()` 配置可能拖慢系統）、Device（裝置記憶體）。`nvidia::gxf::BlockMemoryPool` 以相同大小的 block 配置，`storage_type`：0＝host、1＝device、2＝system。

```yaml
- name: host_memory_pool
  type: nvidia::gxf::BlockMemoryPool
  parameters: { storage_type: 0, block_size: 1024, num_blocks: 5 }
- name: cuda_device_memory_pool
  type: nvidia::gxf::BlockMemoryPool
  parameters: { storage_type: 1, block_size: 1024, num_blocks: 5 }
- name: generator                       # codelet 以參數指定要用的 pool
  type: nvidia::gxf::test::cuda::StreamTensorGenerator
  parameters: { cuda_tensor_pool: cuda_device_memory_pool, host_tensor_pool: host_memory_pool }
```

### CUDA Stream-Ordered Allocator

`nvidia::gxf::StreamOrderedAllocator` 以原生 CUDA API 用 stream 排序的方式配置／釋放**裝置**記憶體，使記憶體操作與同一 stream 的其他 GPU 工作同步。

```yaml
- name: device_memory_pool
  type: nvidia::gxf::StreamOrderedAllocator
  parameters: { device_memory_initial_size: "32KB", device_max_memory_pool_size: "64MB" }
```

### RMM（RAPIDS Memory Manager）

`nvidia::gxf::RMMAllocator` 以 RMM 配置：host（pinned、page-locked，利用 RMM 的 pool 策略）與 device（stream 排序）；依呼叫配置函式時傳入的值決定策略。

```yaml
- name: memory_pool
  type: nvidia::gxf::RMMAllocator
  parameters:
    device_memory_initial_size: "32B"
    host_memory_initial_size: "32KB"
    device_max_memory_pool_size: "64MB"
    host_memory_max_size: "64GB"
```

## 分散式執行（Distributed Execution）

**Segment** 是在單一 GXF runtime context 建立的一組 entity，有自己的排程器，內部以 double buffer transmitter／receiver 連接。Segment 的執行由 **graph worker** 與 **graph driver** 管理，兩者都是 `nvidia::gxf::System` 元件，會阻塞主執行緒並自行產生執行緒，各含一個 IPC server 與 IPC client（服務以 Http／Grpc 提供）。

### GraphWorker

實作一系列 IPC 服務來處理執行 segment 的各步驟。啟動分四步：登錄 IPC 服務並啟動 server → 啟動事件佇列執行緒 → 佇列事件以實例化 segment runner 表 → 佇列事件以與 graph driver 通訊；之後主執行緒阻塞等待。Worker 第一次與 driver 通訊時，會登錄所有 segment 與其位址資訊（IP、port）；driver 發現所有 segment 後就具有全域視野。

```yaml
name: worker_entity
components:
- name: graph_worker
  type: nvidia::gxf::GraphWorker
  parameters:
    server: this_worker_server
    client: client_to_remote_driver
    graph-specs:
      ucx_upstream:   { app-path: gxf/ucx/tests/test_ping_ucx_tx.yaml, manifest-path: gxf/test/distributed/test_graph_worker_manifest.yaml, severity: 4 }
      ucx_downstream: { app-path: gxf/ucx/tests/test_ping_ucx_rx.yaml, manifest-path: gxf/test/distributed/test_graph_worker_manifest.yaml, severity: 4 }
- name: this_worker_server
  type: nvidia::gxf::HttpServer
  parameters: { port: 50001, remote_access: 'True' }
- name: client_to_remote_driver
  type: nvidia::gxf::HttpIPCClient
  parameters: { server_ip_address: localhost, port: 50000 }
```

### GraphDriver

實作 IPC 服務，用於發現各 graph worker 中的所有 segment，並解析 segment 之間的 UCX 連線位址。啟動三步：讀取全域 segment 連線對照設定檔 → 登錄 IPC 服務並啟動 server → 啟動事件佇列執行緒；之後主執行緒阻塞。啟動後監聽所有 worker 的請求。

```yaml
name: driver
components:
- name: driver_server
  type: nvidia::gxf::HttpServer
  parameters: { port: 50000 }
- name: driver_client
  type: nvidia::gxf::HttpIPCClient
- name: graph_driver
  type: nvidia::gxf::GraphDriver
  parameters:
    server: driver_server
    client: driver_client
    connections:                        # 全域連線表：upstream 的 tx 接 downstream 的 rx
      - source: ucx_upstream.tx.signal
        target: ucx_downstream.rx.signal
```

## 日誌（Logging）

實作 codelet 時自動可用 `GXF_LOG_*` 巨集（用法類似 printf，另印出檔名與行號）：

| 巨集 | 等級值 |
|---|---|
| `GXF_LOG_PANIC` 層級 `GXF_LOG_LEVEL_PANIC` | 0 |
| `GXF_LOG_ERROR` | 1 |
| `GXF_LOG_WARNING` | 2 |
| `GXF_LOG_INFO` | 3 |
| `GXF_LOG_DEBUG` | 4 |
| `GXF_LOG_VERBOSE` | 5 |

在 `#include "common/logger.hpp"` **之前**定義 `GXF_LOG_ACTIVE_LEVEL` 可在編譯期略過較低等級的日誌；也可逐檔案設定不同等級。

```cpp
#define GXF_LOG_ACTIVE_LEVEL 2      // 只保留 WARNING(2)、ERROR(1)、PANIC(0)
#include "common/logger.hpp"
```

建置系統中設定：CMake `target_compile_definitions(my_target PRIVATE GXF_LOG_ACTIVE_LEVEL=2)`；編譯器旗標 `-DGXF_LOG_ACTIVE_LEVEL=2`；Bazel 用 `copts = ["-DGXF_LOG_ACTIVE_LEVEL=2"]` 或 `bazel build --copt=-DGXF_LOG_ACTIVE_LEVEL=3 //path:target`。

## 元件工廠（Component Factory）

每個 extension 有自己的工廠，所有元件必須明確登錄。每個元件最多只能有一個基底類別，且基底類別須先登錄才能被使用；工廠與每個元件各需一個 128 位元、在所有 extension 間唯一的識別碼（H1、H2 為前後各半的 64 位元雜湊）。也可不用巨集手動建立工廠。

| 巨集 | 用途 |
|---|---|
| `GXF_EXT_FACTORY_BEGIN()` | 開始定義 `CreateComponentFactory()`，並建立 `DefaultExtension` 物件 |
| `GXF_EXT_FACTORY_SET_INFO(H1,H2,NAME,DESC,AUTHOR,VERSION,LICENSE)` | 設定 extension 資訊 |
| `GXF_EXT_FACTORY_SET_DISPLAY_INFO(DISPLAY_NAME,CATEGORY,BRIEF)` | 額外顯示資訊 |
| `GXF_EXT_FACTORY_END()` | 結束函式並回傳工廠物件 |
| `GXF_EXT_FACTORY_ADD(H1,H2,TYPE,BASE,DESC)` | 登錄元件 |
| `…_ADD_VERBOSE(…,DISPLAY_NAME,BRIEF,DESC)` | 登錄並附完整中繼資料 |
| `…_ADD_LITE(H1,H2,TYPE,BASE)` | 登錄，最少中繼資料 |
| `…_ADD_0 / _ADD_0_VERBOSE / _ADD_0_LITE` | 登錄**沒有基底型別**的元件 |

相關：[[DS800-GC-08-DS-Components]]、[[DS800-GC-06-Ext-Dev-Workflow]]、[[DS800-GC-10-Graph-Execution-Engine]]。
