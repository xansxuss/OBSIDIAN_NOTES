---
title: DeepStream 7.1 Service Maker 插件原始碼解析 - ensemble_render
source: /opt/nvidia/deepstream/deepstream-7.1/service-maker/sources/modules/ensemble_render/ensemble_render.cpp
author: NVIDIA
published:
created: 2026-12-11
description: ensemble_render 原始碼解析：Service Maker DataReceiver結合ds3d::GuardDataRender，由config-path載入自訂3D渲染Custom Processor並以DataMap格式渲染感測器融合結果
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/service-maker/modules
tags:
  - DeepStream
  - ServiceMaker
  - deepstream-7.1
  - sample-code
  - DataReceiver
  - ds3d
  - SensorFusion
---

# ensemble_render 原始碼解析

> 檔案：`ensemble_render.cpp`＋`ensemble_render.hpp`。示範 Service Maker 的 `DataReceiver` 如何與 **ds3d（DeepStream 3D，用於多感測器融合，如攝影機＋光達的場景）框架的 Custom Processor 機制**結合，把管線末端收到的融合結果資料（`DataMap`）交給一個透過設定檔動態載入的渲染外掛。與 [[DS710-SM-MOD-11-LidarFeeder]]（資料「輸入」端，同樣橋接 ds3d）互為對照——一個負責把 LiDAR 原始資料餵進管線，一個負責把管線算完的結果渲染輸出。

## 一、`config-path`——動態載入渲染 Custom Processor 的設定檔路徑

```cpp
DS_CUSTOM_FACTORY_DEFINE_PARAM(config-path, path, ..., "")
...
DS_CUSTOM_FACTORY_DEFINE_WITH_PARAMS(FACTORY_NAME, ..., "new-sample", param_spec, DataReceiver, EnsembleRender)
```
唯一屬性 `config-path` 指向一份 ds3d 格式的設定檔（`ComponentConfig`），內容描述要載入哪個渲染用的 Custom Processor 動態函式庫（`.so`）及其初始化參數——同一個 `ensemble_render` 外掛程式本身不含任何渲染邏輯，渲染邏輯完全由設定檔指定的外部函式庫提供，是一種**外掛的外掛**（plugin-of-plugins）架構。

## 二、`initialize()`——首次呼叫時動態載入並啟動渲染器

```cpp
void initialize(DataReceiver& receiver) {
  using namespace ds3d;
  if (!_initialized) {
    _initialized = true;
    std::string configPath;
    receiver.getProperty("config-path", configPath);
    readFile(configPath, configContent);
    config::parseComponentConfig(configContent, configPath, config);
    c = gst::loadCustomProcessor(config, render, customlib);
    DS_ASSERT(c == ErrCode::kGood);
    c = render.start(config.rawContent, config.filePath);
    DS_ASSERT(c == ErrCode::kGood);
  }
}
```
延遲初始化模式（同 [[DS710-SM-MOD-07-SampleVideoFeeder]] 的延遲開檔）：第一次 `consume()` 被呼叫時才讀取 `config-path` 指定的檔案內容（`readFile`）、解析成 `ds3d::config::ComponentConfig` 結構（`parseComponentConfig`）、再呼叫 `gst::loadCustomProcessor()` 依設定內容動態載入（`dlopen` 等級的）外部渲染函式庫並取得 `GuardDataRender render` 控制代理物件，最後 `render.start()` 啟動渲染器——四個步驟環環相扣，任何一步失敗都用 `DS_ASSERT` 立即中止（ds3d 框架慣用的錯誤檢查巨集，等同斷言失敗則印出訊息並終止程式，適合開發/除錯階段但正式產品通常需要更細緻的錯誤處理）。

## 三、`consume()`——取出 `GstBuffer` 中的 `DataMap` 並呼叫渲染

```cpp
virtual int consume(DataReceiver& receiver, Buffer buffer) {
  if (!_initialized) initialize(receiver);
  GstBuffer* buf = buffer.give();
  gst_buffer_unref(buf);
  c = NvDs3D_Find1stDataMap(buf, datamap);
  ds3d::GuardDataMap guardData(*datamap);
  c = render.render(guardData, [](ds3d::ErrCode err, const ds3d::abiRefDataMap*) {});
  return 1;
}
```
`buffer.give()` 把 Service Maker 的 `Buffer` 物件所有權交還成底層原生的 `GstBuffer*`（`give()` 轉移所有權，呼叫後 Service Maker 端不再管理這塊記憶體，對照只讀取不轉移所有權的其他存取方式），`gst_buffer_unref()` 隨即釋放一次參照計數（因為 ds3d 的 `NvDs3D_Find1stDataMap()` 內部會自行處理參照，呼叫端需要先平衡掉 `give()` 拿到的那一份參照，避免記憶體洩漏——這是跨越 Service Maker C++ 封裝與底層原生 GStreamer buffer 管理機制邊界時常見的手動配平模式）；`NvDs3D_Find1stDataMap()` 從 buffer 的 ds3d user-meta 中找出第一個 `DataMap`（ds3d 框架用來在管線各元件間傳遞異質感測器資料——如點雲、影像、融合結果——的通用容器格式），包成 `GuardDataMap` 後呼叫 `render.render(guardData, callback)` 執行實際渲染，回呼 lambda 在此留空（代表不關心渲染是否非同步回報結果）。

## 四、與其他模組/概念的關係

- `ds3d` Custom Processor 動態載入機制（`loadCustomProcessor`/`ComponentConfig`/`DataMap`）與傳統 DeepStream 3D 範例中 `ds3d::Context`、感測器融合 pipeline 的核心概念一致（見既有 ds3d 相關筆記）。
- 與 [[DS710-SM-MOD-11-LidarFeeder]] 同屬 ds3d 橋接模組，互為資料流的輸入／輸出端鏡像。
- `DataReceiver::IDataConsumer` 介面定義對照 [[DS710-SM-MOD-09-SampleVideoReceiver]]。

## 相關筆記

- [[DS710-SM-MOD-11-LidarFeeder]]
- [[DS710-SM-MOD-09-SampleVideoReceiver]]
