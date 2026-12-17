---
title: "DeepStream 8.0 GXF App C++ API"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/graphtools-docs/docs/text/GXF_App_C%2B%2B_APIs.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: GXF App C++ API：Arg 參數包裝、Application/Segment/GraphEntity 階層與分散式連線（command-based 建圖）
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/GraphComposer
tags:
  - DeepStream
  - GraphComposer
  - GXF
  - Cpp
  - NVIDIA
---

GXF App C++ API 讓你以**命令式**（程式碼）建立並執行 GXF 應用，取代手寫 YAML 圖。核心物件階層：`Application`（含多個 `Segment`）→ `Segment`（含多個 `GraphEntity`）→ `GraphEntity`（含 codelet、transmitter、receiver、scheduling term 等元件）。

## Arg：從應用層設定參數

| 型別 | 說明 |
|---|---|
| `ArgInfo` | 保存 Arg 的型別資訊：`type`（`gxf_parameter_type_t`）、`type_name`、`rank`、`shape` |
| `ArgOverride<T>` | 樣板，覆寫各型別的 ArgInfo；提供 `apply(ArgInfo&)` 與 `wrap(value)`（包成 YAML node）。已特化 `T`、`Handle<T>`、`std::vector<T>`、`std::array<T,N>`、`ProxyComponent`，涵蓋純量、handle、陣列、向量與 proxy 元件 |
| `Arg` | 用於設定 GXF 元件參數的引數介面，支援所有 `gxf_parameter_type_t` |

`Arg` 的建構方式：`Arg(key)`、`Arg(key, value)`、`Arg(key, "字串")`、`Arg(key, Handle<T>)`（值為某元件的 handle）、`Arg(key, ProxyComponent)`，也有對應的右值版本與 `operator=`。

常用存取方法：`as<T>()`（取值）、`key()`、`handle_uid()` / `handle_tid()`、`arg_type_name()`、`arg_info()`、`yaml_node()`、`rank()` / `shape()`、`parameter_type()`、`has_value()`、`value()`（`std::any`）。

### Arg 解析輔助函式

| 函式 | 說明 |
|---|---|
| `parseArgsOfType<T>(first, rest...)` | 從參數包中過濾出型別 T 的物件，回傳 `std::vector<T>` |
| `applyArg(Handle<Component>, const Arg&)` | 把 Arg 套用到元件 |
| `findArg(args, key, type)` | 依 key 與參數型別在 Arg 清單中找，回傳 `Expected<Arg>` |

## Application

以命令式建立與管理應用；使用者實作虛擬函式 `compose()` 來建立並設定 segment 與 entity。**複製與移動建構／賦值皆被刪除**（應用不可複製或搬移）。

| 成員 | 說明 |
|---|---|
| `virtual void compose()` | 建立並設定應用的 segment 與 entity |
| `setConfig(file_path)` / `setConfig(argc, argv)` | 從 YAML 檔（分散式執行 segment 的設定）或命令列載入設定 |
| `createSegment<SegmentT>(name)` | 以指定名稱建立 segment，回傳 `shared_ptr<SegmentT>` |
| `loadExtensionManifest(manifest)` | 載入 extension manifest |
| `connect(source, target, port_maps)` | 以 port 對照連接兩個 segment：在 entity 間加入 UCX 連線（Ucx Transmitter／Receiver），目標端會加 message available term |
| `setSegmentSeverity(name, severity)` | 設定某 segment 的日誌等級（對應 `GXF_LOG_*`） |
| `run()` | 阻塞執行；有多個 segment 時各自非同步啟動，此執行緒等到全部結束 |
| `runAsync()` | 非阻塞執行 |
| `interrupt()` | 非阻塞地停止所有執行中的 segment／entity |
| `wait()` | 阻塞等待圖執行完成 |
| `setWorker(name, args...)` / `setDriver(name, args...)` | 在 Application 根 context 就地加入 `GraphWorker`／`GraphDriver`（此時 context 只應放它們） |
| `create_app<T>(args...)` | 建立應用，回傳 `shared_ptr<T>` |

## Segment

Segment 是在單一 GXF runtime context 建立的一組 graph entity，有自己的排程器，內部以 double buffer 連接。

### 連接相關結構

- `SegmentPort`：segment 上的開放埠，名稱格式 `<Entity名>.<Queue名>`（Queue 即 tx 或 rx 元件名，須與 codelet 的參數 key 相符）；含 `name`、`entity_name`、`queue_name`。
- `PortPair`：entity 與 entity 之間的連線（`source`、`target`，以 tx、rx 元件名指定）。
- `SegmentPortPair`：segment 與 segment 之間的連線，同樣含 `source`、`target`。
- `SchedulerType`：`kGreedy`（單執行緒貪婪式）、`kMultiThread`（多執行緒並行）、`KEventBased`（事件驅動）；常數別名 `Greedy`、`MultiThread`、`EventBased`，用於 `setScheduler`。

### Segment 方法

| 成員 | 說明 |
|---|---|
| `compose()` | 虛擬函式，建立、連接並設定 entity |
| `makeEntity<CodeletT>(name, args...)` | 建立含指定 codelet 的 graph entity；codelet 用來自動產生連線；args 為 `Arg`／`ProxyComponent` |
| `makeEntity(name, args...)` | 建立不含 codelet 的 entity |
| `makeTerm<T>(name, args...)` / `makeResource<T>(name, args...)` | 建立 scheduling term／資源並套用參數，回傳 `ProxyComponent`（尚未真的建立 GXF 原生元件） |
| `setClock<ClockT>(name, args...)` | 為 segment 加入 clock（型別須衍生自 `Clock`） |
| `setScheduler<type>(args...)` / `setScheduler(SchedulerType, arg_list)` | 加入排程器；若 segment 已有 clock 就沿用 |
| `connect(src, dst)` | 在兩個 entity 之間以 double buffer queue 建立 1:1 的 tx／rx 連線 |
| `connect(src, dst, PortPair)` / `connect(src, dst, vector<PortPair>)` | 指定單一／多組 port 對（多對多，依序建立） |
| `name()` / `context()` | 取得 segment 名稱／context |
| `activate()` / `deactivate()` | 啟用／停用所有 graph entity |
| `run()` / `runAsync()` / `interrupt()` / `wait()` | 阻塞執行／非阻塞執行／非阻塞停止（不保證回傳時已停止）／等待結束 |
| `setSeverity(severity)` | 設定 segment 日誌等級（記錄所有等級 ≤ severity 的日誌） |
| `saveToFile(filepath)` | 把 segment 的 entity、元件與參數值存成 YAML |
| `loadParameterFile(filepath)` | 載入 graph entity 的參數檔（遵循 GXF graph specification） |
| `createNetworkContext()` | 建立 Network Context（新增名為 "NetworkContext" 的 entity），供 UCX 連線使用 |
| `createFromProxy(ProxyComponent&, GraphEntityPtr&)` | 依 proxy 的型別資訊在 entity 內實際建立元件 |
| `setup(context, name, runtime_ext)` | 由應用層呼叫，指派 context 與執行時登錄元件用的 extension |
| `setName(name)` | 設定名稱 |

## GraphEntity

`nvidia::gxf::Entity` 的包裝，用來管理可程式化的 graph entity。

| 成員 | 說明 |
|---|---|
| `setup(context, name)` | 以 runtime context 建立可程式化 entity 並命名 |
| `add<T>(name, args...)` / `add<T>(name, arg_list)` | 建立一般元件並設定參數（Transmitter、Receiver、Clock、SchedulingTerm 有專用函式） |
| `get<T>(name)` / `try_get<T>(name)` | 依型別與名稱取得元件：`get` 找不到回傳 null handle；`try_get` 回傳 `Expected`，找不到時不記錄錯誤。另有以完整 C++ 型別名字串查詢的版本 |
| `findAll<T, N>()` | 找出同型別所有元件（最多 N 個） |
| `addCodelet<T>(name, args...)` / `addCodelet(type_name, name, arg_list)` | 加入 codelet（`T` 須衍生自 `Codelet`） |
| `addComponent(type_name, name, arg_list)` | 以完整 C++ 型別名加入元件 |
| `addClock<T>` / `getClock(name)` | 加入／取得 clock（沒指定名稱則回傳第一個） |
| `addSchedulingTerm<T>(name, args...)` / 字串版 | 加入 scheduling term |
| `addTransmitter<T>(name, omit_term, args...)` / 字串版 | 加入 transmitter；名稱須與 codelet 的參數名一致（純量參數：名稱＝key；向量／陣列參數：名稱為 `key_%d`，d 為索引）。`omit_term` 為 true 時**不**自動加入預設的 `DownstreamReceptiveSchedulingTerm` |
| `getTransmitter(name)` | 以名稱查詢 transmitter |
| `addReceiver<T>(name, omit_term, args...)` / 字串版 | 加入 receiver，命名規則同上；預設自動加 `MessageAvailableSchedulingTerm`，`omit_term` 可關閉 |
| `getReceiver(name)` | 以名稱查詢 receiver |
| `configTransmitter(name, capacity, policy, min_size)` | 更新 transmitter 的 capacity／policy 及其下游 receptive term 的 `min_size` |
| `configReceiver(name, capacity, policy, min_size)` | 更新 receiver 的 capacity／policy 及其 message available term 的 `min_size` |
| `activate()` / `deactivate()` | 啟用／停用此 entity |
| `context()` / `eid()` / `is_null()` / `name()` | context、entity ID、是否為空、名稱 |
| `get_codelet()` | 取得關聯的 codelet（無則回傳 null handle） |
| `formatTxName(name)` / `formatRxName(name)` | 回傳依 codelet 參數格式化後、可用於建立 tx／rx 元件的名稱 |
| `updatePort(key, value)` | 以 key 更新 port 值 |

## 使用流程（概念）

1. 繼承 `Application` 並實作 `compose()`；其中 `createSegment<MySegment>("name")`。
2. 在 `Segment::compose()` 內以 `makeEntity<CodeletT>(...)` 建 entity，`makeTerm`／`makeResource` 建 term 與資源，`setClock`／`setScheduler` 設定時鐘與排程器，`connect` 連接 entity。
3. `create_app<MyApp>()` 建立應用，`run()` 執行。

Python 版對應 API 見 [[DS800-GC-14-App-Python-APIs]]；底層核心 API 見 [[DS800-GC-15-Core-Cpp-APIs]]；元件介面見 [[DS800-GC-12-Component-Interfaces]]。
