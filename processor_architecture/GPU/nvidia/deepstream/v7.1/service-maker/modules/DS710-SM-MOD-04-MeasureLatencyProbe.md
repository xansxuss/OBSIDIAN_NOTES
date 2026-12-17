---
title: DeepStream 7.1 Service Maker 插件原始碼解析 - measure_latency_probe
source: /opt/nvidia/deepstream/deepstream-7.1/service-maker/sources/modules/measure_latency_probe/measure_latency_probe.cpp
author: NVIDIA
published:
created: 2026-12-11
description: measure_latency_probe 原始碼解析：Service Maker BufferProbe::IBufferObserver實作，呼叫Buffer::measureLatency()印出各來源每幀端到端延遲(ms)
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/service-maker/modules
tags:
  - DeepStream
  - ServiceMaker
  - deepstream-7.1
  - sample-code
  - BufferProbe
  - Latency
---

# measure_latency_probe 原始碼解析

> 檔案：`measure_latency_probe.cpp`＋`measure_latency_probe.hpp`。本系列 13 個 Service Maker 模組中**最短小**的一個，示範 `BufferProbe::IBufferObserver` 介面（直接操作 `Buffer` 物件本身，而非 `BatchMetadata`）與內建的一行延遲量測 API。

## 一、`IBufferObserver`——直接讀取 Buffer 層級資訊的介面

```cpp
class NvDsMeasureLatency : public BufferProbe::IBufferObserver {
 public:
  virtual probeReturn handleBuffer(BufferProbe& probe, const Buffer& buffer) {
    auto latency_info = buffer.measureLatency();
    for (auto& latency : latency_info) {
      cout << "Source id = " << latency.source_id
          << " Frame_num = " << latency.frame_num
          << " Frame latency = " << latency.latency << " (ms)" << endl;
    }
    return probeReturn::Probe_Ok;
  }
};
```
與前三個模組（[[DS710-SM-MOD-01-AddMessageMetaProbe]]/[[DS710-SM-MOD-02-KittiDumpProbe]]/[[DS710-SM-MOD-03-MeasureFpsProbe]]）都操作 `BatchMetadata` 不同，本模組實作的是 `IBufferObserver`（對照 `buffer_probe.hpp` 定義：`handleBuffer(BufferProbe&, const Buffer&)`），直接拿到 GStreamer buffer 本身的唯讀視圖（`Buffer` 類別，封裝了 `GstBuffer`），而不需要先透過 `BatchMetadata` 這層間接取得。

## 二、`Buffer::measureLatency()`——內建延遲量測，封裝傳統的 `NvDsFrameLatencyInfo` 走訪

```cpp
auto latency_info = buffer.measureLatency();     // 回傳 vector，每個元素對應一路來源
for (auto& latency : latency_info) {
  // latency.source_id, latency.frame_num, latency.latency (ms)
}
```
這行呼叫把傳統 DeepStream C API 需要先呼叫 `nvds_measure_buffer_latency()` 填入 `NvDsFrameLatencyInfo` 陣列、再手動走訪陣列取出 `source_id`/`frame_num`/`latency_msec` 的樣板程式碼（概念與 [[DS800-EXT-39-NvDsVisualization]] 等處提及的延遲量測機制一致），完全封裝成單一方法呼叫並直接回傳 `std::vector`，是 Service Maker 相對傳統 API「把常見樣板操作收斂成一行呼叫」設計哲學的典型範例——延遲量測需要搭配管線啟用 `enable-latency-measurement` 相關設定（`nvds_enable_latency_measurement`）才能取得非零數值，這部分設定由管線層級的 YAML 設定檔負責，`measure_latency_probe` 本身只負責讀取並印出已經算好的結果。

## 三、與其他模組的關係

- 與 `measure_fps_probe` 同屬效能量測類模組，一個量測延遲（`IBufferObserver`，單一 buffer 層級資訊），一個量測吞吐率（`IBatchMetadataObserver`，批次 metadata 層級統計）。
- `BufferProbe` 四種介面（`IBufferObserver`/`IBufferOperator`/`IBatchMetadataObserver`/`IBatchMetadataOperator`）在本系列 13 個模組中各有實例，完整對照見 [[DS710-SM-MOD-01-AddMessageMetaProbe]]。

## 相關筆記

- [[DS710-SM-MOD-03-MeasureFpsProbe]]
- [[DS710-SM-MOD-01-AddMessageMetaProbe]]
