---
title: DeepStream 7.1 Service Maker 應用範例解析 - cpp/deepstream_test4_app
source: /opt/nvidia/deepstream/deepstream-7.1/service-maker/sources/apps/cpp/deepstream_test4_app/deepstream_test4.cpp
author: NVIDIA
published:
created: 2026-12-11
description: Service Maker C++ Pipeline API範例，示範tee分流至nvmsgconv/nvmsgbroker雲端訊息管道，並attach掛載add_message_meta_probe產生事件Metadata
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/service-maker/apps
tags:
  - DeepStream
  - ServiceMaker
  - deepstream-7.1
  - sample-code
  - PipelineAPI
  - Kafka
  - EventMessage
---

# cpp/deepstream_test4_app 原始碼解析

> 檔案：`deepstream_test4.cpp`。對應傳統 Test4（物件偵測結果透過 Kafka 等協定送往雲端）範例，示範如何把 [[DS710-SM-MOD-01-AddMessageMetaProbe]] 模組接上 `nvmsgconv`/`nvmsgbroker` 元件，完整走完「產生事件 Metadata → 轉換成訊息格式 → 發送到雲端」的流程。

## 一、Kafka 連線常數——與 `smart_recording_action` 模組相同的設定慣例

```cpp
#define CONFIG_MSGCONV_PATH ".../dstest4_msgconv_config.yml"
#define KAFKA_PROTO_LIB "/opt/nvidia/deepstream/deepstream/lib/libnvds_kafka_proto.so"
#define MSGBROKER_CONN_STR "localhost;9092"
#define MGSBROKER_TOPIC "test4app"
```
`KAFKA_PROTO_LIB`/`MSGBROKER_CONN_STR` 與 [[DS710-SM-MOD-12-SmartRecordingAction]] 模組的 `proto-lib`/`conn-str` 屬性預設值幾乎相同（同樣指向 Kafka 通訊協定函式庫與本機 9092 埠），顯示 DeepStream 生態系中「雲端訊息」這一類功能（不論是本篇的事件上報，或是智慧錄影的雲端指令）底層共用同一套 `nvds_kafka_proto`/訊息代理基礎設施，只是上層應用情境不同。

## 二、`tee` 分流：畫面顯示 與 雲端訊息兩條獨立管道，各自搭配 `queue`

```cpp
.add("tee", "tee")
.add("queue", "queue1")
.add("queue", "queue2")
.add("nvmsgconv", "msgconv", "config", CONFIG_MSGCONV_PATH)
.add("nvmsgbroker", "msgbroker", "conn-str", MSGBROKER_CONN_STR, "proto-lib", KAFKA_PROTO_LIB, "sync", false, "topic", MGSBROKER_TOPIC)
...
.link("mux", "infer", "converter", "osd", "tee")
.link("tee", "queue1", "sink")
.link("tee", "queue2", "msgconv", "msgbroker")
```
`tee` 分流出的兩條路徑都各自接了一個 `queue` 元件（`queue1`/`queue2`）才繼續往下——這是 GStreamer 處理 `tee` 分流的標準慣例：`tee` 本身不緩衝資料，若下游某一分支處理較慢（例如本例中 `msgconv`/`msgbroker` 牽涉網路 I/O，可能比畫面顯示慢），沒有 `queue` 緩衝會拖慢甚至阻塞另一分支（畫面顯示），各分支接獨立 `queue` 等於讓每條路徑各自在獨立執行緒中運作，互不拖累。本篇示範了與 [[DS710-SM-APP-01-CppAppsrcTest]] 的 `tee` 分流（未使用 `queue`，因為其兩分支都是輕量操作）不同的、需要考量效能隔離的 `tee` 用法。

## 三、`attach("osd", "add_message_meta_probe", "metadata generator")`——掛載位置的選擇

```cpp
.link("mux", "infer", "converter", "osd", "tee")
...
.attach("osd", "add_message_meta_probe", "metadata generator")
```
[[DS710-SM-MOD-01-AddMessageMetaProbe]] 模組掛在 `osd`（OSD 疊字元件）的輸出端，而非更早的 `infer`——因為 `add_message_meta_probe` 只負責「讀取已有的物件 Metadata 並產生對應的 `NVDS_EVENT_MSG_META`」，不需要修改畫面本身，掛在管線任何偵測結果已確定之後的位置都能正確運作，掛在 `osd` 之後的理由通常是沿用慣例（OSD 是常見的「所有推論與追蹤都已完成」的管線標記點），實務上掛在 `infer` 或 `converter` 也能達到相同效果。

## 四、YAML 路徑的簡化——無額外 attach

```cpp
if (...是 yaml...) {
  Pipeline pipeline("deepstream-test4", file);
  pipeline.start().wait();
}
```
與前面幾篇 YAML 路徑通常還會額外呼叫 `pipeline.attach(...)` 掛載 probe 不同，本篇的 YAML 分支**完全不做額外處理**，直接啟動——意味著 `add_message_meta_probe` 等自訂模組的掛載，在使用 YAML 建構管線時，可以直接寫在 YAML 設定檔內容中描述（Service Maker 的 YAML 格式支援宣告 `attach`，不需要程式碼額外補掛），程式化路徑才需要手動呼叫 `.attach()` 補上 YAML 格式未涵蓋或需要動態決定的掛載。

## 五、與其他模組/範例的關係

- `add_message_meta_probe` 模組本身見 [[DS710-SM-MOD-01-AddMessageMetaProbe]]。
- Kafka 雲端訊息基礎設施與 [[DS710-SM-MOD-12-SmartRecordingAction]] 共用同一套協定函式庫。
- `tee`+`queue` 分流效能隔離的對照用法見 [[DS710-SM-APP-01-CppAppsrcTest]]。

## 相關筆記

- [[DS710-SM-MOD-01-AddMessageMetaProbe]]
- [[DS710-SM-MOD-12-SmartRecordingAction]]
- [[DS710-SM-APP-01-CppAppsrcTest]]
