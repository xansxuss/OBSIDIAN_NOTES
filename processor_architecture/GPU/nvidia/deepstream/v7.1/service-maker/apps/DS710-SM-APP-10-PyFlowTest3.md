---
title: DeepStream 7.1 Service Maker 應用範例解析 - python/flow_api/deepstream_test3_app
source: /opt/nvidia/deepstream/deepstream-7.1/service-maker/sources/apps/python/flow_api/deepstream_test3_app/deepstream_test3.py
author: NVIDIA
published:
created: 2026-12-11
description: Service Maker Python Flow API多路來源範例，示範batch_capture()接受URI清單即自動建立多路來源並拼接顯示，程式碼與單路Test1幾乎相同
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/service-maker/apps
tags:
  - DeepStream
  - ServiceMaker
  - deepstream-7.1
  - sample-code
  - FlowAPI
  - Python
  - MultiStream
---

# python/flow_api/deepstream_test3_app 原始碼解析

> 檔案：`deepstream_test3.py`。對應 C++ [[DS710-SM-APP-04-CppTest3]] 的 Flow API 版本，`ObjectCounterMarker` 統計/疊字邏輯與 [[DS710-SM-APP-08-PyFlowTest1]] 逐字相同，本篇值得注意的重點只有一處，但這一處恰好展現了 Flow API 相對 C++ Pipeline API 最大的精簡之處。

## 一、`batch_capture(stream_file_path_list)`——多路來源只是「傳入一個清單」

```python
def deepstream_test3_app(stream_file_path_list):
    pipeline = Pipeline("deepstream-test3")
    flow = Flow(pipeline).batch_capture(stream_file_path_list).infer(CONFIG_FILE_PATH)
    flow.attach(what=Probe("counter", ObjectCounterMarker())).render()()
```
對照單路版本 [[DS710-SM-APP-08-PyFlowTest1]]：`batch_capture([stream_file_path])`（單一元素清單）vs 本篇 `batch_capture(stream_file_path_list)`（任意長度清單）——**程式碼完全相同，差異只在傳入清單的長度**。`batch_capture()` 內部依清單長度自動建立對應數量的來源元件、自動接到 `nvstreammux` 的動態 pad、自動設定 `batch-size`，這一切在 C++ 版本（[[DS710-SM-APP-04-CppTest3]]）需要寫兩個迴圈（一個建立來源、一個連接 pad）才能完成——Flow API 把「多路來源建構」這個常見但繁瑣的樣板邏輯完全封裝進一個方法呼叫，這是高階宣告式 API 相對元件層級 API 最具體的效益展示。

## 二、未使用 `nvmultistreamtiler` 的疊字邏輯是否仍正確？

值得注意的是，C++ 版本 Test3（[[DS710-SM-APP-04-CppTest3]]）額外加了 `nvmultistreamtiler` 把多路畫面拼接成單一輸出，而本篇的 `render()` 是否自動處理多路拼接顯示，取決於 Flow API 內部 `render()` 方法的實作是否偵測到批次大小大於 1 時自動插入 tiler——由於原始碼在此處沒有額外邏輯區分單路/多路，推斷 `render()` 封裝了這個判斷（與 `batch_capture()` 封裝多路來源建構的精簡哲學一致），但詳細行為需參照 `pyservicemaker` 套件本身的 `render()` 實作文件。

## 三、與其他模組/範例的關係

- `ObjectCounterMarker`/`osd` 疊字邏輯完整說明見 [[DS710-SM-APP-08-PyFlowTest1]]（本篇程式碼邏輯逐字相同）。
- C++ 對應版本（含手動多路來源建構迴圈）見 [[DS710-SM-APP-04-CppTest3]]。

## 相關筆記

- [[DS710-SM-APP-08-PyFlowTest1]]
- [[DS710-SM-APP-04-CppTest3]]
