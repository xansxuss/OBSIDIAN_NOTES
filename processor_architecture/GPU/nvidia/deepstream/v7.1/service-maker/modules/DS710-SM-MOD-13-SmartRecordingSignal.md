---
title: DeepStream 7.1 Service Maker 插件原始碼解析 - smart_recording_signal
source: /opt/nvidia/deepstream/deepstream-7.1/service-maker/sources/modules/smart_recording_signal/smart_recording_signal.cpp
author: NVIDIA
published:
created: 2026-12-11
description: smart_recording_signal 原始碼解析：Service Maker SignalHandler::IActionProvider實作，掛接nvdsdssr的sr-done訊號印出智慧錄影完成的檔案路徑與時長
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/service-maker/modules
tags:
  - DeepStream
  - ServiceMaker
  - deepstream-7.1
  - sample-code
  - SignalHandler
  - SmartRecording
---

# smart_recording_signal 原始碼解析

> 檔案：`smart_recording_signal.cpp`（本模組只有單一檔案，無獨立 `.hpp`，與 [[DS710-SM-MOD-06-SampleSignalHandler]] 結構相同）。本系列 13 個模組的最後一個，是 [[DS710-SM-MOD-12-SmartRecordingAction]] 的對應收尾端：監聽 `nvdsdssr`（Smart Recording）元件錄影完成後發出的 `sr-done` 訊號，印出錄下的檔案路徑與時長。

## 一、`sr_done_cb()`——`sr-done` 訊號回呼，讀出 `NvDsSRRecordingInfo`

```cpp
static void sr_done_cb(GstElement* src, NvDsSRRecordingInfo* recordingInfo, void* data, void* user_data) {
  printf("Source recorded at %s/%s. Duration %.2f sec",
         recordingInfo->dirpath, recordingInfo->filename,
         recordingInfo->duration / 1000.0);
}

static const SignalHandler::Callback callbacks[] = {
  {"sr-done", (void*)sr_done_cb},
  {"", (void*) nullptr}
};

class SmartRecordingdHandler : public SignalHandler::IActionProvider {
 public:
  virtual const SignalHandler::Callback* getCallbacks() { return &callbacks[0]; }
};
```
與 [[DS710-SM-MOD-06-SampleSignalHandler]] 完全相同的 `IActionProvider`/`Callback` 掛接樣板，差異只在訊號名稱（`sr-done`）與回呼函式簽名——`sr-done` 是傳統 DeepStream Smart Recording 機制（`gst-nvdssr.h` 定義的 `NvDsSRContext`/`nvdsdssr` 元件）錄影任務完成時觸發的訊號，第二個參數 `NvDsSRRecordingInfo* recordingInfo` 攜帶本次錄影結果：`dirpath`/`filename`（輸出檔案位置，兩者合併才是完整路徑）、`duration`（毫秒為單位的錄影時長，需除以 1000.0 換算成秒顯示）。此結構與回呼簽名直接沿用傳統 C API 的 `gst-nvdssr.h` 標頭定義，**沒有**像其他模組一樣被 Service Maker 的物件導向層再包一層——這說明 Service Maker 的 `SignalHandler` 機制本質上是訊號系統層級的通用包裝，對於訊號攜帶的參數型別仍然直接暴露底層 C 結構，不強制統一成 Service Maker 自有的資料模型。

## 二、`DS_CUSTOM_FACTORY_DEFINE_WITH_SIGNALS(..., "sr-done", SignalHandler, SmartRecordingdHandler)`

```cpp
DS_CUSTOM_FACTORY_DEFINE_WITH_SIGNALS(
  FACTORY_NAME, "smart recording signal handler factory", "signal",
  "this is a smart recording handler factory", "NVIDIA",
  "sr-done", SignalHandler, SmartRecordingdHandler)
```
基底型別是 `SignalHandler`（監聽/接收訊號），與 [[DS710-SM-MOD-12-SmartRecordingAction]] 使用 `SignalEmitter`（主動發送訊號）方向相反，兩者分別掛在管線的不同位置：`smart_recording_action` 掛在接收雲端指令的入口（可能是獨立的訊息處理節點），`smart_recording_signal` 掛在 `nvdsdssr` 元件本身的輸出端監聽完成通知——合起來構成「雲端下指令→`nvdsdssr`執行錄影→本模組回報完成」的完整單向流程。

## 三、與其他模組的關係

- 與 [[DS710-SM-MOD-12-SmartRecordingAction]] 構成智慧錄影功能的完整指令與回報閉環。
- `IActionProvider`/`Callback` 機制與單檔案模組結構對照 [[DS710-SM-MOD-06-SampleSignalHandler]]。

## 相關筆記

- [[DS710-SM-MOD-12-SmartRecordingAction]]
- [[DS710-SM-MOD-06-SampleSignalHandler]]
