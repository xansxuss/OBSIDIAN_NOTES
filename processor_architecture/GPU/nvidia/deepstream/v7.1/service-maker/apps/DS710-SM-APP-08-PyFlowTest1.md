---
title: DeepStream 7.1 Service Maker 應用範例解析 - python/flow_api/deepstream_test1_app
source: /opt/nvidia/deepstream/deepstream-7.1/service-maker/sources/apps/python/flow_api/deepstream_test1_app/deepstream_test1.py
author: NVIDIA
published:
created: 2026-12-11
description: Service Maker Python Flow API基礎範例，示範BatchMetadataOperator/Probe/osd綁定物件統計疊字，Flow(pipeline).batch_capture().infer().attach().render()鏈式語法
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/service-maker/apps
tags:
  - DeepStream
  - ServiceMaker
  - deepstream-7.1
  - sample-code
  - FlowAPI
  - Python
---

# python/flow_api/deepstream_test1_app 原始碼解析

> 檔案：`deepstream_test1.py`。對應 C++ [[DS710-SM-APP-02-CppTest1]] 的 Python Flow API 版本，是理解 Flow API 核心鏈式語法（`batch_capture`→`infer`→`attach`→`render`）與 `BatchMetadataOperator`/`Probe`/`osd` Python 綁定最精簡的入門範例。

## 一、`Flow(pipeline).batch_capture([檔案]).infer(設定檔).attach(probe).render()()`

```python
def deepstream_test1_app(stream_file_path):
    pipeline = Pipeline("deepstream-test1")
    flow = Flow(pipeline).batch_capture([stream_file_path]).infer(CONFIG_FILE_PATH)
    flow.attach(what=Probe("counter", ObjectCounterMarker())).render()()
```
五個鏈式方法呼叫完整描述了 [[DS710-SM-APP-02-CppTest1]] 需要七行 `.add()`+五行 `.link()` 才能表達的管線拓撲：
- **`batch_capture([stream_file_path])`**：建立來源並解碼（對應 `filesrc`+`h264parse`+`nvv4l2decoder`+`nvstreammux`）。
- **`infer(CONFIG_FILE_PATH)`**：加入一個 `nvinfer` 推論元件，用指定設定檔。
- **`attach(what=Probe("counter", ObjectCounterMarker()))`**：掛載一個具名的 probe。
- **`render()`**：加入後處理顯示元件（`nvvideoconvert`+`nvdsosd`+顯示 sink）。
- 結尾的 `()`：啟動管線並阻塞等待結束。

Flow API 把「元件如何串接」這類實作細節完全隱藏，只暴露「做什麼」的語意動詞——這是與 C++ `Pipeline` API 最大的哲學差異：C++ 版本更接近 GStreamer 原生概念（元件、pad、連接），Python Flow 版本更接近「管線階段」的抽象描述，兩者底層最終建構出的 GStreamer 管線拓撲是等價的。

## 二、`BatchMetadataOperator`——`BufferProbe::IBatchMetadataOperator` 的 Python 對應

```python
class ObjectCounterMarker(BatchMetadataOperator):
    def handle_metadata(self, batch_meta):
        for frame_meta in batch_meta.frame_items:
            for object_meta in frame_meta.object_items:
                class_id = object_meta.class_id
                ...
```
`BatchMetadataOperator`（Python）對應 C++ 的 `BufferProbe::IBatchMetadataOperator`（見 [[DS710-SM-MOD-01-AddMessageMetaProbe]]），`handle_metadata(batch_meta)` 對應 C++ 的 `handleData(probe, data)`；走訪方式也從 C++ 的 `Iterator`/`initiateIterator()`/`done()`/`next()` 手動迴圈，簡化成 Python 更自然的**屬性式迭代**：`batch_meta.frame_items`/`frame_meta.object_items` 直接是可迭代的屬性（Python 風格的物件導向封裝，省去顯式迭代器管理），`object_meta.class_id`/`frame_meta.pad_index`/`frame_meta.frame_number` 都是物件屬性而非 getter 方法呼叫——這組命名慣例（`snake_case` 屬性）也符合 Python 慣例，與 C++ API 的 `camelCase` 方法（`classId()`/`padIndex()`）形成鮮明對比，顯示 `pyservicemaker` 並非 C++ API 的機械式繫結，而是依 Python 慣例重新設計過的介面。

## 三、`osd` 模組——Python 版的疊字 Metadata API

```python
display_meta = batch_meta.acquire_display_meta()
label = osd.Text()
label.display_text = text.encode('ascii')
label.x_offset = 10
label.y_offset = 12
label.font.name = osd.FontFamily.Serif
label.font.size = 12
label.font.color = osd.Color(1.0, 1.0, 1.0, 1.0)
label.set_bg_color = True
label.bg_color = osd.Color(0.0, 0.0, 0.0, 1.0)
display_meta.add_text(label)
frame_meta.append(display_meta)
```
對應 C++ 版 [[DS710-SM-MOD-08-SampleVideoProbe]] 中直接填寫 `NvOSD_TextParams` C 結構的做法，Python 版改用 `osd.Text()` 物件搭配屬性賦值（`x_offset`/`y_offset`/`font.name`/`font.size`/`font.color`/`bg_color`），`display_text` 需要 `.encode('ascii')`（Python 字串轉 bytes，因為底層 C API 期望的是 C 字串），`osd.FontFamily.Serif`/`osd.Color(r,g,b,a)` 是列舉與色彩值的 Python 包裝類別——流程仍是「取得 `display_meta`→建立 `Text` 物件→設定屬性→`add_text()`→`append()` 掛回幀」，與 C++ 版本的 `acquire(display_meta)`→填 `NvOSD_TextParams`→`display_meta.add(label)`→`append()` 一一對應。

## 四、`Probe("counter", ObjectCounterMarker())`——具名掛載的 Python 寫法

```python
flow.attach(what=Probe("counter", ObjectCounterMarker()))
```
`Probe(名稱, 處理器物件)` 把一個 Python 類別實例包成可掛載的 probe（對應 C++ `new BufferProbe("counter", new ObjectCounter)`，見 [[DS710-SM-APP-02-CppTest1]]），`attach(what=...)` 是 Flow API 掛載任意物件（不限 probe，也可以是訊號處理器等）的通用方法——Flow API 用具名參數（`what=`）取代 C++ 版本的位置參數，是 Python API 常見的可讀性慣例。

## 五、與其他模組/範例的關係

- C++ 對應版本（元件逐一建構）見 [[DS710-SM-APP-02-CppTest1]]。
- `osd` 疊字欄位對照 C++ 版 [[DS710-SM-MOD-08-SampleVideoProbe]]。
- `BatchMetadataOperator` 介面對照 C++ 版 `IBatchMetadataOperator`，見 [[DS710-SM-MOD-01-AddMessageMetaProbe]]。

## 相關筆記

- [[DS710-SM-APP-02-CppTest1]]
- [[DS710-SM-MOD-08-SampleVideoProbe]]
- [[DS710-SM-MOD-01-AddMessageMetaProbe]]
