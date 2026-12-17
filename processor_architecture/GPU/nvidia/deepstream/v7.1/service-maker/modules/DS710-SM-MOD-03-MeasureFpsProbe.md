---
title: DeepStream 7.1 Service Maker 插件原始碼解析 - measure_fps_probe
source: /opt/nvidia/deepstream/deepstream-7.1/service-maker/sources/modules/measure_fps_probe/measure_fps_probe.cpp
author: NVIDIA
published:
created: 2026-12-11
description: measure_fps_probe 原始碼解析：Service Maker BufferProbe::IBatchMetadataObserver實作，獨立計時執行緒每5秒印出各路即時FPS與累計平均FPS，EOS後凍結該路數值
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/service-maker/modules
tags:
  - DeepStream
  - ServiceMaker
  - deepstream-7.1
  - sample-code
  - BufferProbe
  - Performance
---

# measure_fps_probe 原始碼解析

> 檔案：`measure_fps_probe.cpp`＋`measure_fps_probe.hpp`。Service Maker 自訂模組，實作唯讀版的 `BufferProbe::IBatchMetadataObserver`（相對於 [[DS710-SM-MOD-01-AddMessageMetaProbe]]/[[DS710-SM-MOD-02-KittiDumpProbe]] 用的讀寫版 `IBatchMetadataOperator`），只統計各路串流的即時與累計 FPS，不修改 Metadata 內容。

## 一、`IBatchMetadataObserver` vs `IBatchMetadataOperator`

```cpp
class FPSCounter : public BufferProbe::IBatchMetadataObserver {
  virtual probeReturn handleData(BufferProbe& probe, const BatchMetadata& data) { ... }
};
```
注意參數型別是 `const BatchMetadata& data`（唯讀），對應 `buffer_probe.hpp` 定義的兩種介面之一：`IBatchMetadataObserver` 用於只需要讀取資訊、不改動 Metadata 的場景（本模組只做統計計數），`IBatchMetadataOperator` 用於需要寫入新 Metadata 的場景（[[DS710-SM-MOD-01-AddMessageMetaProbe]] 新增事件訊息、[[DS710-SM-MOD-02-KittiDumpProbe]] 雖不寫 Metadata 但仍選用 operator 介面）。這組唯讀/讀寫介面區分讓 Service Maker 框架在編譯期就能對 probe 的副作用範圍做一定程度的靜態保證。

## 二、獨立排程執行緒——與 buffer probe 回呼解耦的定時統計輸出

```cpp
FPSCounter() {
  scheduler_ = std::thread([&](){
    do {
      std::unique_lock<std::mutex> lock(this->count_mutex);
      this->measure_and_print_unlocked();
      this->cv_.wait_for(lock, std::chrono::seconds(5));     // 每 5 秒印一次
    } while (!this->pause_measurment);
  });
}
virtual ~FPSCounter() {
  { std::unique_lock<std::mutex> lock(this->count_mutex); pause_measurment = true; cv_.notify_one(); }
  scheduler_.join();
}
```
`handleData()` 本身（跑在 GStreamer buffer probe 的呼叫路徑上）只負責**快速記錄**每個 pad 的最新幀次時間與計數（`buf_count[pad_idx]++`），真正的「每 5 秒彙整並印出一次」交給建構子啟動的**獨立背景執行緒**（`scheduler_`），用 `condition_variable::wait_for` 實現定時喚醒＋優雅退出（解構時設定 `pause_measurment=true` 並 `notify_one()` 喚醒執行緒使其檢查旗標後自然結束、`join()` 等待執行緒收尾）。這與 [[DS710-SRC-29-TransferLearningApp]] 的 Producer/Consumer 設計精神一致：**避免在延遲敏感的管線回呼路徑上執行耗時的格式化輸出（`std::cout`），把這類工作移到獨立執行緒**。

## 三、程式碼功能分類

### 1. 即時 FPS 與累計平均 FPS 雙欄位輸出

```cpp
ostr << (1000000 * current_buf_count_source / interval);              // 本次測量區間（5秒）內的即時 FPS
ostr << " (" << (1000000 * this->buf_count_lifetime[pad_idx] / lifetime) << ")\t";  // 開播以來的累計平均 FPS
```
輸出格式 `**FPS: <即時值> (<累計平均值>)`，`current_buf_count_source` 是本次測量區間內新增的幀數（除以區間時長得出即時 FPS），`buf_count_lifetime[pad_idx]` 是該路自第一幀以來的總幀數（除以總時長得出累計平均 FPS）——雙欄位設計讓使用者同時看到「現在跑多快」與「整體平均多快」。

### 2. EOS 偵測——該路串流結束後凍結輸出而非繼續除以增長中的時間差

```cpp
bool source_is_eos = false;
auto last_frame_time = this->last_frame_time.find(pad_idx);
if (last_frame_time != this->last_frame_time.end()) {
  end_time = last_frame_time->second;     // 改用「最後一幀收到的時間」而非「現在」
  source_is_eos = true;
}
if (source_is_eos && end_time < this->last_measurement_time) {
  ostr << "--.--";                        // 已結束且早於上次測量時間點 → 顯示佔位符而非算出遞減的假 FPS
}
```
若某路串流已送達 EOS（透過 `last_frame_time` 是否已記錄且早於目前測量時間點判斷），計算區間的終點改用「最後收到幀的時間」而非「現在」，避免 FPS 分母（時間差）持續增長卻分子（幀數）不再增加，造成數字被錯誤拉低；若該路在更早的測量週期就已結束，則直接顯示 `--.--` 佔位符，不再重複印出過時數值。

### 3. 動態增減來源偵測（`last_pad_idx_count` vs `pad_idxs.size()`）

```cpp
if (this->last_header_print_interval == 0 || this->last_pad_idx_count != this->pad_idxs.size()) {
  this->last_header_print_interval = 0;    // 偵測到來源數量變化（新增/移除串流）時重置表頭列印計時
}
```
`pad_idxs` 每次 `handleData()` 呼叫都會 `clear()` 後重新收集當下所有活躍 pad 的索引，若集合大小與上次不同，代表執行期有來源被動態增加或移除（呼應 [[DS710-SRC-28-ServerApp]] 的 REST API 動態增減串流情境），此時重置表頭列印間隔計數器，確保統計表格能即時反映新的來源組成。

## 四、與其他模組/範例的關係

- `IBatchMetadataObserver`（唯讀）vs `IBatchMetadataOperator`（讀寫）介面區分同 [[DS710-SM-MOD-01-AddMessageMetaProbe]]。
- 獨立執行緒避免阻塞管線主路徑的設計精神對照 [[DS710-SRC-29-TransferLearningApp]] 的 Producer/Consumer 架構。
- 動態增減來源情境對照 [[DS710-SRC-28-ServerApp]]。

## 相關筆記

- [[DS710-SM-MOD-01-AddMessageMetaProbe]]
- [[DS710-SRC-29-TransferLearningApp]]
- [[DS710-SRC-28-ServerApp]]
