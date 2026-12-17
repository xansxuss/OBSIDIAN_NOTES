---
title: DeepStream 7.1 Service Maker 插件原始碼解析 - sample_video_receiver
source: /opt/nvidia/deepstream/deepstream-7.1/service-maker/sources/modules/sample_video_receiver/sample_video_receiver.cpp
author: NVIDIA
published:
created: 2026-12-11
description: sample_video_receiver 原始碼解析：Service Maker DataReceiver::IDataConsumer實作ObjectCounter，掛接appsink的new-sample訊號逐幀統計車輛人數並印出
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/service-maker/modules
tags:
  - DeepStream
  - ServiceMaker
  - deepstream-7.1
  - sample-code
  - DataReceiver
  - appsink
---

# sample_video_receiver 原始碼解析

> 檔案：`sample_video_receiver.cpp`＋`sample_video_receiver.hpp`。示範 `DataReceiver::IDataConsumer` 介面：掛接 `appsink` 的 `new-sample` 訊號，收到每個 buffer 時統計其中的車輛/人數並印出結果——概念上與 [[DS710-SM-MOD-07-SampleVideoFeeder]]（`DataFeeder`，資料「生產」端）互為鏡像，是資料「消費」端的範例。

## 一、`DS_CUSTOM_FACTORY_DEFINE_WITH_SIGNALS`——`new-sample` 訊號註冊

```cpp
DS_CUSTOM_FACTORY_DEFINE_WITH_SIGNALS(
  FACTORY_NAME, "sample video data receiver factory", "signal",
  "this is a sample video data receiver factory to create a data receiver to count objects",
  "NVIDIA", "new-sample", DataReceiver, ObjectCounter)
```
與 [[DS710-SM-MOD-06-SampleSignalHandler]] 相同的訊號型註冊巨集，宣告會用到 `appsink` 標準的 `new-sample` 訊號（`appsink` 收到新 buffer 時觸發），基底型別 `DataReceiver`（`SignalHandler` 的衍生類別，專門包裝 `new-sample`/`new-preroll` 這類「取得樣本」訊號的執行緒安全消費迴圈），實作類別 `ObjectCounter`。

## 二、`ObjectCounter::consume()`——從 `Buffer` 取回 `BatchMetadata` 並走訪統計

```cpp
class ObjectCounter : public DataReceiver::IDataConsumer {
 public:
  virtual int consume(DataReceiver& receiver, Buffer buffer) {
    VideoBuffer video_buffer = buffer;
    BatchMetadata batch_meta = video_buffer.getBatchMetadata();
    batch_meta.iterate([](const FrameMetadata& frame_data) {
      int vehicle_count = 0, person_count = 0;
      frame_data.iterate([&](const ObjectMetadata& object_data) {
        if (object_data.classId() == PGIE_CLASS_ID_VEHICLE) vehicle_count++;
        else if (object_data.classId() == PGIE_CLASS_ID_PERSON) person_count++;
      });
      std::cout << "Object Counter: Pad Idx = " << frame_data.padIndex()
                << " Frame Number = " << frame_data.frameNum()
                << " Vehicle Count = " << vehicle_count
                << " Person Count = " << person_count << std::endl;
    });
    return 1;
  }
};
```
`IDataConsumer::consume(DataReceiver&, Buffer buffer)` 是 `DataReceiver` 的核心回呼介面（對應 `DataFeeder::IDataProvider::read()` 的消費端鏡像）；拿到的 `Buffer` 先轉型為 `VideoBuffer`（`VideoBuffer buffer = ...` 的隱式轉換建構子，與 [[DS710-SM-MOD-07-SampleVideoFeeder]] 回傳 `VideoBuffer` 時用的是同一個類別），再呼叫 `getBatchMetadata()` 取出該 buffer 附掛的批次 Metadata——這一步驟揭示了 Service Maker 中 `Buffer`（或 `VideoBuffer`）與 `BatchMetadata` 的關係：Metadata 是附掛在 buffer 上、隨 buffer 一起在管線中流動的資料，`DataReceiver` 收到 buffer 後可隨時取出其上累積的 Metadata 做後處理，不需要額外的 probe 掛載。

**巢狀 `iterate()` 搭配 lambda** 的寫法（`batch_meta.iterate(...)` 內再呼叫 `frame_data.iterate(...)`）是 Service Maker 走訪 Metadata 的另一種慣用法，相對於前面模組常見的 `Iterator`/`initiateIterator()`/`done()`/`next()` 手動迴圈寫法，`iterate(lambda)` 省去手動管理迭代器狀態，適合「只需走訪一次、不需中途提早結束」的簡單統計情境。

## 三、`consume()` 回傳值 `int`

```cpp
return 1;
```
回傳值用於告知框架是否繼續接收下一筆資料（概念上類似 GStreamer `GstFlowReturn`），`1` 代表「成功，繼續」；若實作需要提前終止接收，則可回傳其他約定數值（視框架內部對 `IDataConsumer::consume()` 回傳值的規範而定）。

## 四、與其他模組的關係

- 統計邏輯與目的對照 [[DS710-SM-MOD-08-SampleVideoProbe]]（`BufferProbe`版本：掛在管線中段即時統計+疊字顯示，本模組掛在 `appsink` 收尾只統計+印出）。
- `DataReceiver` 與 `DataFeeder`（[[DS710-SM-MOD-07-SampleVideoFeeder]]）同為 `SignalHandler` 衍生類別，互為資料流的消費／生產端鏡像。

## 相關筆記

- [[DS710-SM-MOD-08-SampleVideoProbe]]
- [[DS710-SM-MOD-07-SampleVideoFeeder]]
- [[DS710-SM-MOD-06-SampleSignalHandler]]
