---
title: DeepStream 7.1 Service Maker 應用範例解析 - python/flow_api/deepstream_test4_app
source: /opt/nvidia/deepstream/deepstream-7.1/service-maker/sources/apps/python/flow_api/deepstream_test4_app/deepstream_test4.py
author: NVIDIA
published:
created: 2026-12-11
description: Service Maker Python Flow API範例，示範.fork()分流與.publish()雲端訊息發送的高階語意，對應C++版tee+nvmsgconv+nvmsgbroker手動串接
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/service-maker/apps
tags:
  - DeepStream
  - ServiceMaker
  - deepstream-7.1
  - sample-code
  - FlowAPI
  - Python
  - Kafka
---

# python/flow_api/deepstream_test4_app 原始碼解析

> 檔案：`deepstream_test4.py`。對應 C++ [[DS710-SM-APP-05-CppTest4]] 的 Flow API 版本，本篇完全不含任何行內 Python 類別定義（連 `ObjectCounterMarker` 都沒有），純粹用鏈式方法呼叫完成整個雲端事件上報管線，是觀察 Flow API「高階到什麼程度」的最佳範例。

## 一、`.fork()`——`tee` 分流的高階語意

```python
flow = Flow(pipeline).batch_capture([stream_file_path]).infer(CONFIG_FILE_PATH)
flow = flow.attach(what="add_message_meta_probe", name="message_generator").fork()
flow.publish(msg_broker_proto_lib=KAFKA_PROTO_LIB, msg_broker_conn_str=MSGBROKER_CONN_STR,
             topic=MGSBROKER_TOPIC, msg_conv_config=CONFIG_MSGCONV_PATH)
flow.render()
flow()
```
`.fork()` 對應 C++ 版 [[DS710-SM-APP-05-CppTest4]] 手動 `.add("tee", "tee")` 搭配 `.link("tee", ...)` 分出多條路徑的操作——呼叫後，`flow` 變數代表的管線狀態分裂成一個可以**繼續串接多條獨立後續路徑**的分岔點：本篇從這個分岔點接出兩條路徑，一條呼叫 `.publish(...)`（送往雲端），另一條呼叫 `.render()`（顯示畫面），兩者都是從同一個 `flow`（`fork()` 之後的狀態）出發呼叫，而非像 Test1~3 一路鏈到底。

## 二、`.attach(what="字串", name="...")`——用字串指定具名外掛模組

```python
flow.attach(what="add_message_meta_probe", name="message_generator")
```
與 [[DS710-SM-APP-08-PyFlowTest1]] 的 `attach(what=Probe("counter", ObjectCounterMarker()))`（傳入一個 Python 物件）不同，本篇 `what` 參數直接傳入**字串** `"add_message_meta_probe"`——這代表 Flow API 的 `attach()` 支援兩種掛載對象：行內定義的 Python 處理器物件，或依名稱查找已註冊的**具名外掛模組**（即 C++ 系列範例反覆出現的 [[DS710-SM-MOD-01-AddMessageMetaProbe]]，透過 `DS_CUSTOM_PLUGIN_DEFINE` 註冊的同一個外掛，在 Python 端只需要字串名稱就能掛載，不需要額外的 Python 繫結程式碼）——這呼應了 C++ 版本 `.attach("osd", "add_message_meta_probe", "metadata generator")` 的字串具名掛載語法，顯示具名外掛模組在 C++/Python 兩種 API 之間是共通、可以跨語言重用的。

## 三、`.publish(...)`——封裝 `nvmsgconv`+`nvmsgbroker` 兩個元件為一次呼叫

```python
flow.publish(
    msg_broker_proto_lib=KAFKA_PROTO_LIB,
    msg_broker_conn_str=MSGBROKER_CONN_STR,
    topic=MGSBROKER_TOPIC,
    msg_conv_config=CONFIG_MSGCONV_PATH
)
```
對照 C++ 版本需要分別 `.add("nvmsgconv", ..., "config", ...)` 與 `.add("nvmsgbroker", ..., "conn-str", ..., "proto-lib", ..., "topic", ...)` 兩個元件、再手動 `.link()` 串接，Python Flow API 的 `.publish()` 一次性接受所有必要參數（訊息轉換設定檔、協定函式庫路徑、連線字串、主題名稱），內部自動建立並串接這兩個元件——「上報到雲端訊息系統」被抽象成單一具名動作，而非「先轉換格式、再送到代理伺服器」的兩階段元件概念，是 Flow API 語意抽象層級的又一例證。

## 四、`.render()`/`flow()` 分開呼叫——與其他範例合併呼叫的風格差異

```python
flow.render()
flow()
```
本篇把 `.render()` 與最終啟動呼叫 `flow()` 拆成兩行（而非像前面範例寫成 `flow.render()()` 一行），純粹是程式碼風格差異，語意與前面範例相同：`.render()` 完成管線描述的最後一步建構，`flow()` 才是真正啟動並阻塞等待執行緒。

## 五、與其他模組/範例的關係

- `add_message_meta_probe` 模組本身見 [[DS710-SM-MOD-01-AddMessageMetaProbe]]。
- C++ 對應版本（`tee`+`queue`+`nvmsgconv`+`nvmsgbroker` 手動串接）見 [[DS710-SM-APP-05-CppTest4]]。
- `attach()` 的物件式掛載對照見 [[DS710-SM-APP-08-PyFlowTest1]]。

## 相關筆記

- [[DS710-SM-MOD-01-AddMessageMetaProbe]]
- [[DS710-SM-APP-05-CppTest4]]
- [[DS710-SM-APP-08-PyFlowTest1]]
