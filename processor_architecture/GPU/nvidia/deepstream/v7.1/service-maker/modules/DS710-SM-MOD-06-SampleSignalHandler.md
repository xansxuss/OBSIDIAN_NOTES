---
title: DeepStream 7.1 Service Maker 插件原始碼解析 - sample_signal_handler
source: /opt/nvidia/deepstream/deepstream-7.1/service-maker/sources/modules/sample_signal_handler/sample_signal_handler.cpp
author: NVIDIA
published:
created: 2026-12-11
description: sample_signal_handler 原始碼解析：Service Maker SignalHandler::IActionProvider實作，示範掛接nvinfer的model-updated訊號印出模型更新狀態
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/service-maker/modules
tags:
  - DeepStream
  - ServiceMaker
  - deepstream-7.1
  - sample-code
  - SignalHandler
  - ModelUpdate
---

# sample_signal_handler 原始碼解析

> 檔案：`sample_signal_handler.cpp`（本模組只有單一檔案，無獨立 `.hpp`）。Service Maker 中最單純的 `SignalHandler` 範例，示範如何掛接 GStreamer 元件任意具名訊號（本例為 `nvinfer` 的 `model-updated`，即模型熱更新完成時觸發的訊號）的通用機制。

## 一、`SignalHandler::IActionProvider`——通用訊號回呼註冊介面

```cpp
static void infer_model_updated_cb(GstElement* gie, int err, const char* config_file, void* user_data) {
  const char *err_str = (err == 0 ? "ok" : "failed");
  std::cout << "\nModel Update Status:" << err_str << std::endl;
}

static const SignalHandler::Callback callbacks[] = {
  {"model-updated", (void*)infer_model_updated_cb},
  {"", (void*) nullptr}          // 陣列結束標記
};

class ModelUpdatedHandler : public SignalHandler::IActionProvider {
 public:
  virtual const SignalHandler::Callback* getCallbacks() {
    return &callbacks[0];
  }
};
```
`SignalHandler`（見 [[DS710-SM-MOD-01-AddMessageMetaProbe]] 系列共用的核心標頭 `signal_handler.hpp`）是比 `BufferProbe` 更底層、更通用的「掛接任意 GObject 訊號」機制——`BufferProbe` 專門處理 buffer/metadata 走訪，而 `SignalHandler` 可以掛接任何 GStreamer 元件透過 `g_signal_new()` 註冊的具名訊號（例如 `appsrc` 的 `need-data`、`appsink` 的 `new-sample`，或本例 `nvinfer` 的 `model-updated`）。`Callback{name, fn}` 結構把「訊號名稱字串」與「回呼函式指標」配對，陣列以 `{"", nullptr}` 作結束標記（類似 C 字串以 `\0` 結尾的設計慣例），框架內部走訪此陣列並對每一組呼叫 `g_signal_connect()` 完成綁定。

## 二、`model-updated` 訊號——`nvinfer` 模型熱更新的完成通知

```cpp
static void infer_model_updated_cb(GstElement * gie, int err, const char * config_file, void* user_data)
```
回呼函式簽名的前三個參數（`GstElement* gie, int err, const char* config_file`）對應 `nvinfer` 元件內部 `g_signal_new("model-updated", ...)` 註冊時宣告的訊號參數型別——`err` 為 0 表示更新成功、非 0 表示失敗，`config_file` 是觸發此次更新所用的設定檔路徑。此訊號是 DeepStream 模型熱更新機制（透過 REST API 或程式化觸發 `nvinfer` 重新載入模型，而不需重啟整個 Pipeline，與 [[DS710-SRC-28-ServerApp]] 的動態控制情境相關）完成後的非同步通知管道，應用程式可藉由掛接此訊號得知更新是否成功，而不需要輪詢狀態。

## 三、`DS_CUSTOM_FACTORY_DEFINE_WITH_SIGNALS`——訊號型 factory 的註冊巨集

```cpp
DS_CUSTOM_FACTORY_DEFINE_WITH_SIGNALS(
  FACTORY_NAME, "sample signal handler factory", "signal",
  "this is a signal handler factory", "NVIDIA",
  "model-updated",            // 宣告此 factory 會用到的訊號名稱
  SignalHandler, ModelUpdatedHandler)
```
對照前幾個模組使用的 `DS_CUSTOM_FACTORY_DEFINE_WITH_PARAMS`（宣告可設定屬性），本巨集改宣告「此 factory 會監聽的訊號名稱清單」，是 Service Maker 外掛註冊系統依插件行為類型（屬性型 vs 訊號型）提供的對應巨集變體；基底型別固定為 `SignalHandler`，實作類別為 `ModelUpdatedHandler`。

## 四、與其他模組的關係

- `SignalHandler` 是 [[DS710-SM-MOD-07-SampleVideoFeeder]]（`DataFeeder`）與 `sample_video_receiver`（`DataReceiver`）的共同基底類別，三者皆透過 `IActionProvider`/`Callback` 機制掛接訊號，但 `DataFeeder`/`DataReceiver` 額外封裝了執行緒安全的資料生產/消費邏輯，本模組則是最原始、未加工的訊號掛接範例。

## 相關筆記

- [[DS710-SM-MOD-01-AddMessageMetaProbe]]
- [[DS710-SM-MOD-07-SampleVideoFeeder]]
- [[DS710-SRC-28-ServerApp]]
