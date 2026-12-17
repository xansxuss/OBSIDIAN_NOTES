---
title: DeepStream 7.1 Service Maker 應用範例解析 - python/pipeline_api/deepstream_test4_app
source: /opt/nvidia/deepstream/deepstream-7.1/service-maker/sources/apps/python/pipeline_api/deepstream_test4_app/deepstream_test4.py
author: NVIDIA
published:
created: 2026-12-11
description: Service Maker Python Pipeline API範例，手動tee+queue+nvmsgconv+nvmsgbroker串接Kafka雲端上報，對應C++版Test4拓撲
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/service-maker/apps
tags:
  - DeepStream
  - ServiceMaker
  - deepstream-7.1
  - sample-code
  - PipelineAPI
  - Python
  - Kafka
---

# python/pipeline_api/deepstream_test4_app 原始碼解析

> 檔案：`deepstream_test4.py`。對應 C++ [[DS710-SM-APP-05-CppTest4]] 的 Pipeline API 寫法，與 Flow API 版 [[DS710-SM-APP-11-PyFlowTest4]] 的 `.fork()`/`.publish()` 高階語意相對，本篇完整攤開 `tee`/`queue`/`nvmsgconv`/`nvmsgbroker` 每一個元件，是三種 API 風格（C++ Pipeline / Python Flow / Python Pipeline）在同一個場景下最適合並列比較的範例。

## 一、手動 `tee`+雙 `queue` 分流——與 C++ 版本逐行對應

```python
(Pipeline(PIPELINE_NAME).add("filesrc", "src", {"location": file_path})...
    .add("nvosdbin", "osd").add("tee", "tee").add("queue", "queue1").add("queue", "queue2")
    .add("nvmsgconv", "msgconv", {"config": CONFIG_MSGCONV_PATH})
    .add("nvmsgbroker", "msgbroker", {"conn-str": MSGBROKER_CONN_STR, "proto-lib": KAFKA_PROTO_LIB, "sync": False, "topic": MGSBROKER_TOPIC})
    .link("mux","infer", "osd", "tee", "queue1", "sink")
    .link("tee", "queue2", "msgconv", "msgbroker")
    .attach("osd", "add_message_meta_probe", "metadata generator"))
```
拓撲與 C++ 版 [[DS710-SM-APP-05-CppTest4]] 完全一致：`osd` 之後接 `tee` 分成兩條獨立路徑——`queue1→sink`（顯示路徑）與 `queue2→msgconv→msgbroker`（Kafka 上報路徑），`.link("mux","infer", "osd", "tee", "queue1", "sink")` 與 `.link("tee", "queue2", "msgconv", "msgbroker")` 兩次獨立的 `.link()` 呼叫分別描述主線與分支，`queue` 元件在兩條路徑的分岔點各加一個，用來解耦兩條路徑的緩衝（避免其中一條路徑處理較慢時回壓阻塞另一條）——與 Flow API 版 `.fork()`（[[DS710-SM-APP-11-PyFlowTest4]]）把這整段 `tee`+雙 `queue` 樣板封裝成單一方法呼叫形成鮮明對比。

## 二、字串具名掛載 `add_message_meta_probe`——三種 API 共用同一外掛模組

```python
.attach("osd", "add_message_meta_probe", "metadata generator")
```
與 C++ 版、Flow API 版（[[DS710-SM-APP-11-PyFlowTest4]]）使用同一個具名外掛模組 [[DS710-SM-MOD-01-AddMessageMetaProbe]]，再次印證具名外掛模組是 Service Maker 三種 API 介面（C++ Pipeline／Python Flow／Python Pipeline）共用的最底層可重用單元，只有建構管線本身的語法風格不同。

## 三、與其他模組/範例的關係

- C++ 對應版本見 [[DS710-SM-APP-05-CppTest4]]；Flow API 對應版本（`.fork()`/`.publish()`）見 [[DS710-SM-APP-11-PyFlowTest4]]。
- `add_message_meta_probe` 模組本身見 [[DS710-SM-MOD-01-AddMessageMetaProbe]]。

## 相關筆記

- [[DS710-SM-APP-05-CppTest4]]
- [[DS710-SM-APP-11-PyFlowTest4]]
- [[DS710-SM-MOD-01-AddMessageMetaProbe]]
