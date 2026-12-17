---
title: DeepStream 7.1 Service Maker 應用範例解析 - cpp/deepstream_test5_app
source: /opt/nvidia/deepstream/deepstream-7.1/service-maker/sources/apps/cpp/deepstream_test5_app/deepstream_test5.cpp
author: NVIDIA
published:
created: 2026-12-11
description: Service Maker C++ Pipeline API旗艦範例，多管線平行執行+nvmultiurisrcbin/CameraBin/nvurisrcbin三種來源模式+智慧錄影+模型熱更新+動態來源增刪+效能監控的完整生產級應用
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/service-maker/apps
tags:
  - DeepStream
  - ServiceMaker
  - deepstream-7.1
  - sample-code
  - PipelineAPI
  - MultiStream
  - SmartRecording
  - DynamicSource
---

# cpp/deepstream_test5_app 原始碼解析

> 檔案：`deepstream_test5.cpp`（24KB，本系列 17 篇應用範例中規模最大的一篇）。對應傳統 Test5（生產級參考應用，整合動態來源增刪、智慧錄影、模型熱更新、效能監控於一身）的 Service Maker 版本，是理解 Service Maker **如何串起前面所有模組**（`add_message_meta_probe`、`smart_recording_action`/`smart_recording_signal`）與**進階 `Pipeline` API 功能**（多管線、訊息回呼、按鍵監聽）的集大成範例。

## 一、多管線平行執行——一支程式同時跑多條獨立 Pipeline

```cpp
for (unsigned int idx = 0; idx < config_files.size(); idx++) {
  pipelines.push_back(std::make_unique<Pipeline>(pipeline_name.c_str(), config_files[idx]));
  Pipeline& pipeline = *pipelines.back().get();
  ...
}
for (auto& pipeline : pipelines) { pipeline->wait(); }
```
命令列可傳入多組 `-c`（管線設定檔）與 `-s`（來源清單檔），兩者數量須相等；外層迴圈依序建立**互相獨立**的 `Pipeline` 物件（各自的 YAML 設定檔＋來源清單），全部 `start()` 後才統一在最後迴圈 `wait()`——這是單一應用程式內同時管理多條獨立管線（例如一台機器跑兩組各自獨立的推論批次）的標準模式，所有管線共用的物件（`otf_triggers`/`tiler_event_handlers`/`perf_monitors`/`smart_record_objects`）都用 `std::vector<std::unique_ptr<T>>` 存放以延長生命週期（這些物件必須活到管線結束才能解構）。

## 二、`MsgMetaGenerator`——比 [[DS710-SM-MOD-01-AddMessageMetaProbe]] 更進階的感測器感知版本

```cpp
class MsgMetaGenerator : public BufferProbe::IBatchMetadataOperator {
 public:
  MsgMetaGenerator(const std::map<uint32_t, SensorInfo> &sensor_map, const std::vector<std::string> labels, int frame_interval=1) ...
  virtual probeReturn handleData(BufferProbe& probe, BatchMetadata& data) {
    ...
    auto source_id = (*frame_itr)->sourceId();
    auto itr = sensor_map_.find(source_id);
    if (itr != sensor_map_.end()) {
      event_user_meta.generate(**obj_itr, **frame_itr, sensor, uri, labels_);
      ...
```
與模組版 `add_message_meta_probe`（固定 `frame-interval` 屬性、不知道感測器資訊）不同，本篇在應用程式層級**行內定義**了一個強化版，建構子直接接收 `sensor_map`（來源 ID→感測器資訊，供動態增減來源場景下正確回報是哪一路攝影機）與 `labels`（類別標籤清單，用於產生包含人類可讀類別名稱的事件訊息）——`sourceId()`（來源 ID）而非前述模組常用的 `padIndex()`，在多路動態來源情境下兩者可能不同（pad 索引是管線內部編號，source ID 是來源本身的邏輯編號，動態增減來源時更穩定）。

## 三、三種來源建構模式（由 `source_config` 設定檔內容決定走哪條路）

```cpp
if (source_config.useMultiUriSrcBin()) {
  pipeline.add("nvmultiurisrcbin", "multiurisrcbin");
  pipeline["multiurisrcbin"].set(source_config.getProperties())
                            .set("uri-list", ...).set("sensor-id-list", ...).set("sensor-name-list", ...);
} else if (source_config.useCameraBin()) {
  // CSI / V4L2 攝影機，依類型組出不同的 caps/videoconvert 鏈
} else {
  // 一般 nvurisrcbin 多路 URI
}
```
- **`nvmultiurisrcbin`**：單一元件內建支援多 URI 清單＋動態增刪來源（`uri-list`/`sensor-id-list`/`sensor-name-list` 屬性），是三種模式中最精簡、最適合雲端/邊緣裝置動態調整來源數量的場景。
- **CameraBin（CSI/V4L2）**：手動組出 `nvarguscamerasrc`（CSI，僅 Jetson）/`v4l2src`（V4L2 裝置）→ `capsfilter` → `videoconvert`/`nvvideoconvert` → `queue` → `mux` 的完整鏈，依 `__aarch64__` 平台巨集與攝影機型態分支組裝不同的轉換元件序列（x86 平台 V4L2 來源多一道 `videoconvert`，因為原始相機畫面通常不在 NVMM 記憶體，需要先轉成一般記憶體格式再轉換到 GPU）。
- **一般 `nvurisrcbin`**：與 [[DS710-SM-APP-04-CppTest3]] 相同的多路來源模式，但連接語法改用 `.link({src_name, "mux"}, {"vsrc_%u", ""})`——來源端指定 `vsrc_%u`（virtual source pad 樣板）而非單純空字串，用於支援來源動態增刪時的 pad 管理。

## 四、智慧錄影整合——動態建立 `CustomObject` 並掛接到每一路來源

```cpp
auto object = CommonFactory::getInstance().createObject("smart_recording_action", "sr_action");
auto* sr_action = dynamic_cast<SignalEmitter*>(object.get());
sr_action->set("proto-lib", ..., "conn-str", ..., "msgconv-config-file", ..., "proto-config-file", ..., "topic-list", "test5-sr");
...
for (每一路來源) {
  sr_action->attach("start-sr", pipeline[src_name]);
  sr_action->attach("stop-sr", pipeline[src_name]);
  pipeline[src_name].connectSignal("smart_recording_signal", "sr", "sr-done");
}
```
`CommonFactory::getInstance().createObject("smart_recording_action", "sr_action")` 是**不透過 `Pipeline::attach()`、直接向全域 Factory 註冊表依名稱建立一個獨立 `CustomObject`** 的用法（與前面所有範例都是透過 `pipeline.attach(元件, 模組名, ...)` 掛在某個元件上不同）；建立後 `dynamic_cast` 回 `SignalEmitter*`，再逐一呼叫 `sr_action->attach("start-sr", pipeline[src_name])` 把它與每一路來源元件建立「訊號發送目標」關係（對應 [[DS710-SM-MOD-12-SmartRecordingAction]] 的 `emitter_->emit("start-sr", object_map_[camera_id], ...)` 內部邏輯——`object_map_` 正是靠這個 `attach()` 呼叫累積建立），`connectSignal("smart_recording_signal", "sr", "sr-done")` 則把 [[DS710-SM-MOD-13-SmartRecordingSignal]] 掛上去監聽完成通知。

## 五、模型熱更新與 Tiler 事件監控（輔助類別，非 BufferProbe）

```cpp
otf_triggers.push_back(std::make_unique<NvDsModelEngineWatchOTFTrigger>(&pipeline[pgie], model_engine_file));
tiler_event_handlers.push_back(std::make_unique<NvDsTilerEventHandler>(&pipeline["tiler"], &pipeline["osd"], &pipeline["sink"]));
```
`NvDsModelEngineWatchOTFTrigger`／`NvDsTilerEventHandler`（定義於應用程式自帶的 `lib/model_engine_watch_otf_trigger.hpp`/`tiler_event_handler.hpp`，非 Service Maker 核心框架一部分，屬於 Test5 範例自身的輔助工具類別）分別負責「監看模型檔案異動並觸發 `nvinfer` 熱更新（對應 [[DS710-SM-MOD-06-SampleSignalHandler]] 監聽的 `model-updated` 訊號正是由此類觸發後的結果）」與「處理 Tiler 滑鼠點擊等互動事件」，兩者都接收元件的控制代理（`&pipeline[pgie]` 等）作為建構參數，顯示 `Element`（`pipeline["名稱"]` 回傳型別）可以自由傳遞給框架之外的輔助類別使用。

## 六、`pipeline.start(回呼)`——攔截管線訊息處理動態來源增刪與狀態轉換

```cpp
pipeline.start([&](Pipeline &p, const Pipeline::Message &msg) {
  const Pipeline::StateTransitionMessage *state_change_msg = dynamic_cast<...>(&msg);
  const Pipeline::DynamicSourceMessage *source_change_msg = dynamic_cast<...>(&msg);
  if (state_change_msg) { ... 偵測 sink 進入 PLAYING 時才啟動 tiler_event_handler/otf_trigger ... }
  if (source_change_msg) {
    if (source_change_msg->isSourceAdded()) { ... sensor_map 新增、perf_monitor.addStream() ... }
    else { ... sensor_map.erase()、perf_monitor.removeStream() ... }
    if (is_ipc) { ... 處理 nvunixfdsink 的 socket-path 動態重新指派 ... }
  }
});
```
`Pipeline::Message` 是一個多型基底，用 `dynamic_cast` 判斷實際訊息子型別（`StateTransitionMessage`/`DynamicSourceMessage`），對應傳統 GStreamer Bus Message 機制（`GST_MESSAGE_STATE_CHANGED` 等）但改用型別安全的 C++ 多型取代字串/列舉比對；`DynamicSourceMessage` 攜帶 `source_id`/`uri`/`sensor_id`/`sensor_name` 以及是新增或移除的旗標，`nvmultiurisrcbin` 在執行期動態增刪來源時會送出這類訊息，應用程式藉此同步更新 `sensor_map`（供 `MsgMetaGenerator` 正確對應來源）與效能監控（`perf_monitor.addStream()`/`removeStream()`）——IPC（`ipc://` URI）來源另外處理對應的 `nvunixfdsink` socket 路徑重新指派，確保動態增刪來源時 Unix domain socket 路徑不會衝突。

## 七、`pipeline.install()`——鍵盤互動控制（暫停/恢復/停止）

```cpp
pipeline.install([&perf_monitor](Pipeline& pipeline, int key) {
  switch (key) {
    case 'p': pipeline.pause(); perf_monitor.pause(); break;
    case 'r': pipeline.resume(); perf_monitor.resume(); break;
    case 'q': pipeline.stop(); break;
  }
});
```
`Pipeline::install()` 註冊一個鍵盤輸入回呼，讓使用者在終端機執行期間按鍵即可暫停/恢復/停止管線（同時連動效能監控的暫停/恢復），是生產級參考應用常見的互動除錯功能。

## 八、與其他模組/範例的關係

- `MsgMetaGenerator` 概念對照模組版 [[DS710-SM-MOD-01-AddMessageMetaProbe]]。
- 智慧錄影雙向機制完整串接 [[DS710-SM-MOD-12-SmartRecordingAction]] 與 [[DS710-SM-MOD-13-SmartRecordingSignal]]。
- 多路來源建構的三種模式與 [[DS710-SM-APP-04-CppTest3]] 的單純 `nvurisrcbin` 迴圈模式對照。
- 傳統對應範例的動態來源增刪、智慧錄影、模型熱更新機制請參照既有 DS 7.1 sample_apps Test5 相關筆記。

## 相關筆記

- [[DS710-SM-MOD-01-AddMessageMetaProbe]]
- [[DS710-SM-MOD-12-SmartRecordingAction]]
- [[DS710-SM-MOD-13-SmartRecordingSignal]]
- [[DS710-SM-APP-04-CppTest3]]
