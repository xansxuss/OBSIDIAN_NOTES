---
title: DeepStream 7.1 Service Maker 應用範例解析 - python/flow_api/deepstream_test2_app
source: /opt/nvidia/deepstream/deepstream-7.1/service-maker/sources/apps/python/flow_api/deepstream_test2_app/deepstream_test2.py
author: NVIDIA
published:
created: 2026-12-11
description: Service Maker Python Flow API範例，示範.infer().track().infer().infer()鏈式語法串接PGIE+Tracker+兩層SGIE的多層推論拓撲
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/service-maker/apps
tags:
  - DeepStream
  - ServiceMaker
  - deepstream-7.1
  - sample-code
  - FlowAPI
  - Python
  - Tracker
  - SGIE
---

# python/flow_api/deepstream_test2_app 原始碼解析

> 檔案：`deepstream_test2.py`。對應 C++ [[DS710-SM-APP-03-CppTest2]] 的 Flow API 版本，`ObjectCounterMarker`/`osd` 疊字邏輯與 [[DS710-SM-APP-08-PyFlowTest1]] 完全相同（略去重複說明），本篇重點在 Flow API 如何用鏈式呼叫表達**多層推論串接**（PGIE→Tracker→兩層 SGIE）。

## 一、`.infer().track().infer().infer()`——鏈式呼叫表達多層推論拓撲

```python
flow = Flow(pipeline).batch_capture([stream_file_path]).infer(PGIE_CONFIG_FILE_PATH)
flow = flow.track(ll_config_file=TRACKER_LL_CONFIG_FILE, ll_lib_file=TRACKER_LL_LIB_FILE)
flow = flow.infer(config=SGIE1_CONFIG_FILE_PATH)
flow = flow.infer(config=SGIE2_CONFIG_FILE_PATH)
flow.attach(what=Probe("counter", ObjectCounterMarker())).render()()
```
與 [[DS710-SM-APP-08-PyFlowTest1]] 只呼叫一次 `.infer()`（單一 PGIE）不同，本篇示範 `.infer()` 方法可以**連續呼叫多次**，每次呼叫都在管線中追加一個新的 `nvinfer` 元件——這對應 C++ 版 [[DS710-SM-APP-03-CppTest2]] 中三個獨立命名的 `nvinfer` 元件實例（`infer`/`vehicle_make_classifier`/`vehicle_type_classifier`）依序 `.link()` 串接；Flow API 不需要使用者手動命名與連接，每次 `.infer()` 呼叫自動接在前一階段之後，形成一條隱式串接的鏈。`.track(ll_config_file=..., ll_lib_file=...)` 插入追蹤器階段，對應 C++ 版的 `.add("nvtracker", ...)`。

## 二、鏈式呼叫的「重新賦值」寫法 vs 連續鏈結寫法

```python
flow = Flow(pipeline).batch_capture([...]).infer(...)
flow = flow.track(...)
flow = flow.infer(...)
flow = flow.infer(...)
```
本篇每次呼叫都重新賦值給 `flow` 變數（而非像 [[DS710-SM-APP-08-PyFlowTest1]]／C++ 版那樣寫成一整條不中斷的鏈），這是因為 Flow API 的每個方法呼叫**回傳一個新的（或同一個，依實作而定）`Flow` 物件代表目前管線狀態**，兩種寫法在語意上等價，純粹是程式碼風格選擇——當管線階段較多、需要插入中間變數檢查或依條件決定下一步時，分開賦值的寫法可讀性較好；階段少且線性時，一整條鏈式呼叫更精簡（如 [[DS710-SM-APP-08-PyFlowTest1]]）。

## 三、與 C++ 版本管線拓撲的對照

| 階段 | C++（[[DS710-SM-APP-03-CppTest2]]） | Python Flow（本篇） |
|---|---|---|
| 來源+解碼+批次 | `filesrc`+`h264parse`+`nvv4l2decoder`+`nvstreammux` 四個 `.add()` | `.batch_capture([file])` 一次呼叫 |
| PGIE | `.add("nvinfer", "infer", ...)` | `.infer(PGIE_CONFIG_FILE_PATH)` |
| Tracker | `.add("nvtracker", "tracker", ...)` | `.track(ll_config_file=..., ll_lib_file=...)` |
| SGIE1/SGIE2 | 兩次 `.add("nvinfer", ...)` | 兩次 `.infer(config=...)` |
| 疊字+顯示 | `.add("nvvideoconvert")`+`.add("nvdsosd")`+`.add(sink)` | `.render()` |

這張對照表顯示 Flow API 與 C++ `Pipeline` API 是**同一套底層管線建構機制的兩種語言繫結**，差異純粹在抽象層級（C++ 版本保留了「元件」概念，Python Flow 版本把常見的管線階段封裝成語意動詞），兩者產出的實際 GStreamer 管線拓撲應當完全相同。

## 四、與其他模組/範例的關係

- `ObjectCounterMarker`/`osd` 疊字邏輯完整說明見 [[DS710-SM-APP-08-PyFlowTest1]]（本篇程式碼邏輯逐字相同）。
- C++ 對應版本（含 Tracker/SGIE 設定檔路徑說明）見 [[DS710-SM-APP-03-CppTest2]]。

## 相關筆記

- [[DS710-SM-APP-08-PyFlowTest1]]
- [[DS710-SM-APP-03-CppTest2]]
