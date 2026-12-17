---
title: DeepStream 7.1 Service Maker 插件原始碼解析 - lidar_feeder
source: /opt/nvidia/deepstream/deepstream-7.1/service-maker/sources/modules/lidar_feeder/lidar_feeder.cpp
author: NVIDIA
published:
created: 2026-12-11
description: lidar_feeder 原始碼解析：Service Maker DataFeeder結合ds3d::GuardDataLoader，由config-path載入自訂LiDAR資料讀取器並包裝成GstBuffer餵入appsrc
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/service-maker/modules
tags:
  - DeepStream
  - ServiceMaker
  - deepstream-7.1
  - sample-code
  - DataFeeder
  - ds3d
  - LiDAR
---

# lidar_feeder 原始碼解析

> 檔案：`lidar_feeder.cpp`＋`lidar_feeder.hpp`。與 [[DS710-SM-MOD-10-EnsembleRender]] 成對的資料「輸入」端模組：透過 ds3d 框架的 Custom Processor 機制動態載入一個 LiDAR 資料讀取器（Loader），把讀到的點雲資料包裝成 `GstBuffer` 餵給管線前端的 `appsrc`。

## 一、`DS3DBuffer`——釋放多餘參照的 `Buffer` 衍生類別

```cpp
class DS3DBuffer : public Buffer {
 public:
  DS3DBuffer() : Buffer() {}
  DS3DBuffer(OpaqueBuffer *buffer) : Buffer(buffer) {
    gst_buffer_unref(buffer_);
  }
};
```
本模組自訂了一個小型 `Buffer` 衍生類別：建構時除了呼叫基底類別建構子包入原生 `OpaqueBuffer*`，額外多呼叫一次 `gst_buffer_unref(buffer_)`——這是因為下方 `NvDs3D_CreateGstBuf()`（ds3d 提供的輔助函式，見下）建立 `GstBuffer` 時會讓呼叫端持有一份額外的參照計數，若不手動釋放，每次 `read()` 呼叫都會洩漏一份參照；`DS3DBuffer` 把這個配平動作封裝進建構子，避免在 `read()` 主邏輯中重複撰寫。與 [[DS710-SM-MOD-10-EnsembleRender]] 的 `consume()` 中手動呼叫 `gst_buffer_unref()` 是同一類問題（跨越 ds3d 原生 API 與 Service Maker C++ 封裝邊界時的參照計數配平），只是一個封裝進類別、一個直接寫在函式體。

## 二、`LiDARDataSource::initialize()`——與 `EnsembleRender` 對稱的動態載入流程

```cpp
void initialize(DataFeeder &feeder) {
  feeder.getProperty("config-path", configPath);
  readFile(configPath, configContent);
  config::parseComponentConfig(configContent, configPath, config);
  c = gst::loadCustomProcessor(config, loader, customlib);
  DS_ASSERT(c == ErrCode::kGood);
}
```
與 [[DS710-SM-MOD-10-EnsembleRender]] 幾乎一模一樣的四步驟（讀取屬性→讀檔→解析設定→動態載入），差異僅在載入目標型別：這裡取得的是 `GuardDataLoader loader`（資料讀取代理），而非 `GuardDataRender render`（渲染代理）——ds3d 框架用同一套 Custom Processor 載入機制支援「讀取」與「渲染」兩種不同職責的外部函式庫，由設定檔內容決定實際載入哪一個，`loadCustomProcessor()` 的模板參數依傳入的代理物件型別自動對應正確的介面。

## 三、`read()`——啟動讀取器並逐筆轉換資料格式

```cpp
Buffer read(DataFeeder &feeder, unsigned int size, bool &eos) {
  if (!_initialized) initialize(feeder);
  if (loader.state() == State::kNone) {
    DataProcessUserData *uData = (DataProcessUserData *)loader.getUserData();
    c = loader.start(uData->configContent, uData->configPath);
    DS_ASSERT(c == ErrCode::kGood);
  }
  c = loader.readData(datamap);
  eos = (c == ErrCode::KEndOfStream);
  if (!eos) {
    c = NvDs3D_CreateGstBuf(buffer_, datamap.abiRef(), false);
    return DS3DBuffer(buffer_);
  } else {
    return DS3DBuffer();
  }
}
```
### 1. 延遲啟動（二階段初始化）
`initialize()` 只負責載入函式庫並取得 `loader` 代理，`loader.start()` 的實際啟動動作則延後到 `read()` 第一次真正被呼叫、且 `loader.state() == State::kNone`（尚未啟動）時才執行——這是比前面模組更細緻的二階段延遲初始化：先「連結」，真正要用時才「啟動」，讓 `initialize()` 與 `start()` 的失敗責任分開（載入函式庫失敗 vs 啟動讀取流程失敗，各自獨立檢查）。

### 2. `loader.readData(datamap)` → `eos` 判定
`ErrCode::KEndOfStream` 是 ds3d 框架約定的「資料來源已讀完」錯誤碼，與 [[DS710-SM-MOD-07-SampleVideoFeeder]] 單純檢查 `fread()` 回傳值是否為 0 的 EOS 判斷方式不同——ds3d 框架有自己一套標準化的 `ErrCode` 列舉來傳達各種狀態（成功、結束、失敗等），`DataFeeder::read()` 介面要求的 `bool& eos` 輸出參數則是 Service Maker 這層再把 ds3d 的錯誤碼轉譯回框架通用的布林旗標。

### 3. `NvDs3D_CreateGstBuf()`——把 `DataMap` 包裝回 `GstBuffer`
讀到的 `datamap`（`ds3d::GuardDataMap`，與 [[DS710-SM-MOD-10-EnsembleRender]] 渲染端收到的是同一種容器格式）透過 `NvDs3D_CreateGstBuf(buffer_, datamap.abiRef(), false)` 轉換回原生 `GstBuffer*`，再用 `DS3DBuffer(buffer_)` 包成 Service Maker 的 `Buffer` 物件回傳給 `DataFeeder` 框架送入管線——第三個參數 `false` 控制是否連帶複製資料內容（`false` 代表不複製，直接包裝既有記憶體以避免不必要的拷貝）。

## 四、與其他模組的關係

- 與 [[DS710-SM-MOD-10-EnsembleRender]] 同屬 ds3d 橋接模組，使用完全相同的 `ComponentConfig`/`loadCustomProcessor`/`DataMap` 機制，互為資料流的輸入／輸出端。
- `DataFeeder::IDataProvider` 介面與延遲初始化模式對照 [[DS710-SM-MOD-07-SampleVideoFeeder]]。

## 相關筆記

- [[DS710-SM-MOD-10-EnsembleRender]]
- [[DS710-SM-MOD-07-SampleVideoFeeder]]
