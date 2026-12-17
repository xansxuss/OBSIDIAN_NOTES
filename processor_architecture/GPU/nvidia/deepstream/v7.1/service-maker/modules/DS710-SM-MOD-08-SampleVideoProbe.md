---
title: DeepStream 7.1 Service Maker 插件原始碼解析 - sample_video_probe
source: /opt/nvidia/deepstream/deepstream-7.1/service-maker/sources/modules/sample_video_probe/sample_video_probe.cpp
author: NVIDIA
published:
created: 2026-12-11
description: sample_video_probe 原始碼解析：Service Maker BufferProbe::IBatchMetadataOperator實作CountMarker，統計車輛/人數並用DisplayMetadata疊加文字於畫面
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/service-maker/modules
tags:
  - DeepStream
  - ServiceMaker
  - deepstream-7.1
  - sample-code
  - BufferProbe
  - OSD
---

# sample_video_probe 原始碼解析

> 檔案：`sample_video_probe.cpp`＋`sample_video_probe.hpp`。示範 `BufferProbe::IBatchMetadataOperator` 搭配 `DisplayMetadata`，統計每幀的車輛數／人數並疊加文字到畫面上——與傳統範例 [[DS710-SRC-01-AppsrcTest]]／Test1 的 `osd_sink_pad_buffer_probe()` 中統計並疊字的邏輯完全對應，只是改用 Service Maker 的物件導向 API。

## 一、`font-size` 屬性與插件註冊

```cpp
DS_CUSTOM_FACTORY_DEFINE_PARAM(font-size, integer, "font-size", "size of the font to show the counter", 12)
...
DS_CUSTOM_FACTORY_DEFINE_WITH_PARAMS(FACTORY_NAME, ..., probe_param_spec, BufferProbe, CountMarker)
```
唯一屬性 `font-size`（預設 12），與前述各 probe 模組相同的註冊樣板，差異僅在參數與基底/實作類別名稱（`BufferProbe`/`CountMarker`）。

## 二、`CountMarker`——統計並產生 `DisplayMetadata` 疊字

```cpp
class CountMarker : public BufferProbe::IBatchMetadataOperator {
  virtual probeReturn handleData(BufferProbe &probe, BatchMetadata &data) {
    for (每一幀 frame_itr) {
      int vehicle_count = 0, person_count = 0;
      for (每一物件 obj_itr) {
        if (classId == PGIE_CLASS_ID_VEHICLE) vehicle_count++;
        else if (classId == PGIE_CLASS_ID_PERSON) person_count++;
      }
      DisplayMetadata display_meta;
      if (data.acquire(display_meta)) {
        std::stringstream ss; ss << "Person=" << person_count << ",Vehicle=" << vehicle_count;
        NvOSD_TextParams label = NvOSD_TextParams{str.c_str(), 10, 12, {font, font_size, {1,1,1,1}}, 1, {0,0,0,1}};
        display_meta.add(label);
        frame_itr->append(display_meta);
      }
    }
  }
};
```
統計邏輯（雙層巢狀迭代器走訪幀→物件、依 `classId()` 累計計數）與 [[DS710-SM-MOD-05-ResnetTensorParser]] 的物件走訪模式相同；差異在輸出端：本模組不產生新的偵測框 `ObjectMetadata`，而是取得一個 `DisplayMetadata`（`data.acquire(display_meta)`，與 `ObjectMetadata`/`EventMessageUserMetadata` 同屬「向 BatchMetadata 的物件池借用一塊可寫結構」的統一模式），填入標準的 `NvOSD_TextParams`（文字內容、x/y 座標偏移、字型與顏色、背景顏色）後 `append()` 到該幀——`NvOSD_TextParams` 結構本身與傳統 apps-common OSD 疊字 API（[[DS710-SRC-01-AppsrcTest]] 等範例中 `osd_sink_pad_buffer_probe()` 填寫的 `txt_params`）完全相同，Service Maker 只是把「取得→填寫→掛載」三步驟封裝得更一致。

## 三、與其他模組/範例的關係

- `DisplayMetadata`/`ObjectMetadata`/`EventMessageUserMetadata` 都透過 `BatchMetadata::acquire()` 向物件池借用，是 Service Maker Metadata API 的統一慣例，對照 [[DS710-SM-MOD-01-AddMessageMetaProbe]]、[[DS710-SM-MOD-05-ResnetTensorParser]]。
- OSD 疊字欄位與目的對照傳統範例 [[DS710-SRC-01-AppsrcTest]]。
- 統計邏輯與 `sample_video_receiver`（[[DS710-SM-MOD-09-SampleVideoReceiver]]）幾乎相同，差別只在一個透過 `BufferProbe`（掛在管線中段的 pad 上即時統計並疊字顯示），另一個透過 `DataReceiver`（掛在 `appsink` 收尾只統計並印出，不疊字）。

## 相關筆記

- [[DS710-SM-MOD-05-ResnetTensorParser]]
- [[DS710-SM-MOD-09-SampleVideoReceiver]]
- [[DS710-SRC-01-AppsrcTest]]
