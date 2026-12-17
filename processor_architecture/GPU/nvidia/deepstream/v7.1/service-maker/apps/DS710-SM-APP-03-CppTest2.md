---
title: DeepStream 7.1 Service Maker 應用範例解析 - cpp/deepstream_test2_app
source: /opt/nvidia/deepstream/deepstream-7.1/service-maker/sources/apps/cpp/deepstream_test2_app/deepstream_test2.cpp
author: NVIDIA
published:
created: 2026-12-11
description: Service Maker C++ Pipeline API範例，示範nvtracker+兩層nvinfer(SGIE)的物件分類二次推論鏈結，與YAML/程式化兩種建構路徑下probe掛載位置的差異
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/service-maker/apps
tags:
  - DeepStream
  - ServiceMaker
  - deepstream-7.1
  - sample-code
  - PipelineAPI
  - Tracker
  - SGIE
---

# cpp/deepstream_test2_app 原始碼解析

> 檔案：`deepstream_test2.cpp`。對應傳統 Test2（PGIE 偵測＋Tracker＋兩層 SGIE 分類）範例的 Service Maker 版本，管線拓撲與 [[DS710-SM-APP-02-CppTest1]] 高度相似，差異在多了追蹤器與二次分類推論鏈結，可與傳統 Test2 範例直接對照理解 `nvtracker`/多層 `nvinfer` 串接的設定方式。

## 一、四個元件型態常數——PGIE/Tracker/兩個 SGIE 的設定檔路徑

```cpp
#define PGIE_CONFIG_FILE_PATH ".../deepstream-test2/dstest2_pgie_config.yml"
#define TRACKER_LL_CONFIG_FILE ".../config_tracker_NvDCF_perf.yml"
#define TRACKER_LL_LIB_FILE ".../libnvds_nvmultiobjecttracker.so"
#define SGIE1_CONFIG_FILE_PATH ".../dstest2_sgie1_config.yml"
#define SGIE2_CONFIG_FILE_PATH ".../dstest2_sgie2_config.yml"
```
`TRACKER_LL_CONFIG_FILE`/`TRACKER_LL_LIB_FILE` 是 `nvtracker` 元件的兩個關鍵屬性：`ll-lib-file` 指定底層追蹤演算法函式庫（本例為 NvDCF 低階函式庫），`ll-config-file` 指定該演算法的細部參數設定——這組設定在傳統 DeepStream 範例與 Service Maker 版本中完全共用同一份設定檔格式，顯示 Service Maker 只是換了一層 C++ API 外殼，底層元件與設定檔規格不變。

## 二、管線鏈結：PGIE → Tracker → 兩層 SGIE（車輛品牌/車型二次分類）

```cpp
pipeline.add("nvinfer", "infer", "config-file-path", PGIE_CONFIG_FILE_PATH)
    .add("nvtracker", "tracker", "ll-config-file", TRACKER_LL_CONFIG_FILE, "ll-lib-file", TRACKER_LL_LIB_FILE)
    .add("nvinfer", "vehicle_make_classifier", "config-file-path", SGIE1_CONFIG_FILE_PATH)
    .add("nvinfer", "vehicle_type_classifier", "config-file-path", SGIE2_CONFIG_FILE_PATH)
    ...
    .link("mux", "infer", "tracker", "vehicle_make_classifier", "vehicle_type_classifier", "converter", "osd", "sink")
```
三個 `nvinfer` 元件實例（`infer`/`vehicle_make_classifier`/`vehicle_type_classifier`）依序串接——第一層 `infer`（PGIE，Primary GIE）做物件偵測，`tracker` 賦予追蹤 ID，後兩層（SGIE，Secondary GIE）分別做「車輛品牌」與「車型」二次分類，分類結果會附掛到 `tracker` 已追蹤的物件上——這是 DeepStream 多層推論（PGIE→SGIE 串接）的標準拓撲，Service Maker 的 `.add()`/`.link()` 鏈式呼叫讓這個多層串接關係在程式碼中一目了然（依序排列的元件名稱清單），相較傳統寫法需要逐一 `gst_element_link()` 更精簡。

## 三、YAML 建構路徑：probe 掛在 `converter` 而非 `infer`

```cpp
Pipeline pipeline("deepstream-test2", file);
pipeline.attach("converter", new BufferProbe("counter", new ObjectCounter)).start().wait();
```
對照程式化建構路徑掛在 `converter` 上的方式相同（見下），但本篇與 [[DS710-SM-APP-02-CppTest1]] 的差異在於：Test1 把統計 probe 掛在 `infer`（PGIE 輸出端，物件剛偵測完、尚未經過追蹤），Test2 把 probe 掛在 `converter`（經過 Tracker 與兩層 SGIE 之後、OSD 疊字之前）——因為 Test2 的管線目的是展示追蹤與分類的完整結果，統計與疊字自然選在所有推論都完成後的最後一個 Metadata 已確定的位置進行，避免在中途（例如 Tracker 剛輸出、SGIE 尚未附加分類結果時）做統計造成誤導。

## 四、程式化建構路徑：同一元件同時掛載 inline probe 與具名模組

```cpp
.attach("converter", new BufferProbe("counter", new ObjectCounter))
.attach("converter", "sample_video_probe", "my probe")
```
與 [[DS710-SM-APP-02-CppTest1]] 相同的雙重掛載模式（行內 `ObjectCounter` 統計印出 ＋ 具名 `sample_video_probe` 統計疊字），但本篇的 `sample_video_probe` 呼叫省略了 `font-size` 參數（使用模組預設值 12，見 [[DS710-SM-MOD-08-SampleVideoProbe]]），顯示 `.attach()` 的屬性鍵值對參數都是選用的，未提供則套用模組 factory 註冊時宣告的預設值。

## 五、與其他模組/範例的關係

- PGIE→Tracker→SGIE 多層推論拓撲與設定檔規格與傳統 Test2 範例完全對應。
- `ObjectCounter`/YAML 建構/`pipeline["名稱"]` 存取等 `Pipeline` API 共通概念見 [[DS710-SM-APP-02-CppTest1]]。
- `sample_video_probe` 模組見 [[DS710-SM-MOD-08-SampleVideoProbe]]。

## 相關筆記

- [[DS710-SM-APP-02-CppTest1]]
- [[DS710-SM-MOD-08-SampleVideoProbe]]
