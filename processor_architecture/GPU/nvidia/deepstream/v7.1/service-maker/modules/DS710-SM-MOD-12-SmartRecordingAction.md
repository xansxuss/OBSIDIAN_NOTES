---
title: DeepStream 7.1 Service Maker 插件原始碼解析 - smart_recording_action
source: /opt/nvidia/deepstream/deepstream-7.1/service-maker/sources/modules/smart_recording_action/smart_recording_action.cpp
author: NVIDIA
published:
created: 2026-12-11
description: smart_recording_action 原始碼解析：SignalEmitter::IActionOwner實作，橋接雲端Cloud2DeviceReceiver(Kafka)下達的start-sr/stop-sr指令觸發對應串流的smart recording
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/service-maker/modules
tags:
  - DeepStream
  - ServiceMaker
  - deepstream-7.1
  - sample-code
  - SignalEmitter
  - SmartRecording
  - Kafka
---

# smart_recording_action 原始碼解析

> 檔案：`smart_recording_action.cpp`＋`smart_recording_action.hpp`。本系列最後一對、也是唯一同時橋接「雲端訊息」與「GStreamer 訊號發送」兩端的模組：接收雲端（透過 Kafka 等協定）下達的智慧錄影開始/停止指令，轉換成對應串流元件（`nvdsdssr`，Smart Recording 元件）的 `start-sr`/`stop-sr` GObject 訊號並**主動發送**出去——與前面所有「接收/監聽訊號」的模組（`SignalHandler`）方向相反，本模組使用的是 `SignalEmitter`（**主動觸發**訊號的介面）。與同為智慧錄影主題的 [[DS710-SM-MOD-13-SmartRecordingSignal]]（監聽錄影完成通知）形成完整的「下指令→做錄影→回報完成」閉環。

## 一、五個屬性：雲端訊息協定連線設定

```cpp
DS_CUSTOM_FACTORY_DEFINE_PARAM(proto-lib, string, ..., "/opt/nvidia/deepstream/deepstream/lib/libnvds_kafka_proto.so")
DS_CUSTOM_FACTORY_DEFINE_PARAM(conn-str, string, ..., "127.0.0.1;9092")
DS_CUSTOM_FACTORY_DEFINE_PARAM(proto-config-file, path, ..., ".../cfg_kafka.txt")
DS_CUSTOM_FACTORY_DEFINE_PARAM(msgconv-config-file, path, ..., "")
DS_CUSTOM_FACTORY_DEFINE_PARAM(topic-list, string, ..., "")
```
五個屬性組合起來描述「如何連到雲端訊息代理（Message Broker）接收控制指令」：`proto-lib`（通訊協定實作函式庫，預設走 Kafka）、`conn-str`（`ip;port` 格式的連線字串，預設本機 Kafka 的 9092 埠）、`proto-config-file`（協定本身的設定檔）、`msgconv-config-file`（訊息轉換器設定檔，用於對應感測器清單）、`topic-list`（要訂閱的 Kafka 主題清單）——與傳統 DeepStream 的 `nvmsgbroker`/`nvmsgconv` 元件設定參數完全對應，代表 Service Maker 這裡是把雲到端（Cloud-to-Device, C2D）訊息接收的底層邏輯包進一個獨立類別 `Cloud2DeviceReceiver`，由本模組設定並啟動。

## 二、`SmartRecordingAction`——雙重繼承銜接「雲端回呼」與「GStreamer 訊號發送」

```cpp
class SmartRecordingAction :
 public SignalEmitter::IActionOwner,
 public Cloud2DeviceReceiver::ISmartRecordingController {
```
雙重介面繼承清楚表達本類別的橋接角色：`Cloud2DeviceReceiver::ISmartRecordingController` 是雲端訊息接收端呼叫的回呼介面（實作 `startSmartRecord()`/`stopSmartRecord()`），`SignalEmitter::IActionOwner` 則是向 Service Maker 框架註冊「本物件能發出哪些具名訊號動作」的介面（`list()` 回傳 `{"start-sr", "stop-sr"}`）——兩者在同一個類別內銜接，形成「雲端訊息進來 → 轉換成 GStreamer 訊號發出去」的橋樑。

### 1. `onAttached()`——首次掛載時建立雲端連線＋建立來源 ID 對應表
```cpp
virtual void onAttached(SignalEmitter* emitter, const std::string& action, const std::string& object_name) {
  emitter_ = emitter;
  if (!receiver.hasHandler(this)) receiver.addHandler(this);
  if (!receiver.isConnected()) { ... receiver.connect(config); }
  auto pos = object_name.rfind('_');
  int64_t source_id = std::stoll(object_name.substr(pos+1));
  object_map_.insert({source_id, object_name});
}
```
`receiver` 是檔案層級的**靜態（跨所有物件實例共用）** `Cloud2DeviceReceiver`（`static deepstream::Cloud2DeviceReceiver receiver;`，定義於全域命名空間），`hasHandler`/`addHandler`/`isConnected`/`connect` 一系列守衛判斷確保多個串流（多次 `onAttached()` 呼叫）共用同一條雲端連線，而不是每個串流各自連一次 Kafka；物件名稱（`object_name`）依照慣例以 `"name_id"` 格式命名，`rfind('_')` 取出最後一個底線後的子字串解析出來源編號（`source_id`），建立 `source_id → object_name` 的對應表，供雲端下達指令時（只知道 camera_id，不知道物件名稱）反查之用。

### 2. `startSmartRecord()`/`stopSmartRecord()`——指令轉換成訊號發送
```cpp
virtual void startSmartRecord(int64_t camera_id, uint32_t *sessionId,
                    unsigned int startTime, unsigned int duration, void *userData) {
  emitter_->emit("start-sr", object_map_[camera_id], sessionId, startTime, duration, userData, nullptr);
}
virtual void stopSmartRecord(int64_t camera_id, uint32_t sessionId) {
  emitter_->emit("stop-sr", object_map_[camera_id], sessionId, nullptr);
}
```
雲端訊息觸發 `Cloud2DeviceReceiver` 呼叫這兩個回呼（簽名對應傳統 `NvDsSRContext` 智慧錄影 API 的 `NvDsSRStart()`/`NvDsSRStop()` 參數：`sessionId`/`startTime`/`duration`），本模組不直接呼叫錄影 API，而是透過 `emitter_->emit("start-sr", object_map_[camera_id], ...)` **依照物件名稱找到對應的 GStreamer 元件並發送 `start-sr`/`stop-sr` 具名訊號**——真正執行錄影動作的邏輯留給 `nvdsdssr`（Smart Record）元件自身的訊號處理器，本模組只負責「翻譯」雲端指令為訊號呼叫，職責單一。

## 三、`DS_CUSTOM_FACTORY_DEFINE_WITH_PARAMS(..., "start-sr/stop-sr", ..., SignalEmitter, SmartRecordingAction)`

基底型別是 `SignalEmitter`（而非之前各訊號模組使用的 `SignalHandler`）——`SignalEmitter` 與 `SignalHandler` 互為一組訊號方向相反的基底類別：`SignalHandler` 用於「監聽」別人發出的訊號（`IActionProvider`），`SignalEmitter` 用於「主動發送」訊號給其他元件（`IActionOwner`）。

## 四、與其他模組的關係

- 與 [[DS710-SM-MOD-13-SmartRecordingSignal]] 構成智慧錄影的完整指令/回報閉環：本模組「下指令觸發錄影」，對方「監聽錄影完成回報」。
- `SignalEmitter`/`IActionOwner` 與 `SignalHandler`/`IActionProvider` 的對照見本筆記；`SignalHandler` 基礎用法見 [[DS710-SM-MOD-06-SampleSignalHandler]]。

## 相關筆記

- [[DS710-SM-MOD-13-SmartRecordingSignal]]
- [[DS710-SM-MOD-06-SampleSignalHandler]]
