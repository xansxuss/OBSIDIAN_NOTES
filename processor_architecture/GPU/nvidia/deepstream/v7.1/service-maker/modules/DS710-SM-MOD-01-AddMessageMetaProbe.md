---
title: DeepStream 7.1 Service Maker 插件原始碼解析 - add_message_meta_probe
source: /opt/nvidia/deepstream/deepstream-7.1/service-maker/sources/modules/add_message_meta_probe/add_message_meta_probe.cpp
author: NVIDIA
published:
created: 2026-12-11
description: add_message_meta_probe 原始碼解析：Service Maker BufferProbe::IBatchMetadataOperator實作，依frame-interval屬性為每個物件產生NVDS_EVENT_MSG_META
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/service-maker/modules
tags:
  - DeepStream
  - ServiceMaker
  - deepstream-7.1
  - sample-code
  - BufferProbe
  - EventMsgMeta
---

# add_message_meta_probe 原始碼解析

> 檔案：`add_message_meta_probe.cpp`（插件註冊）＋ `add_message_meta_probe.hpp`（邏輯實作）。這是 **DeepStream 7.1 Service Maker**（新一代 C++/Python 高階管線建構框架，取代直接操作 `GstElement*`/`NvDsBatchMeta` 的傳統寫法）的自訂模組範例，示範如何實作 `BufferProbe::IBatchMetadataOperator` 介面，為每個物件附加 `NVDS_EVENT_MSG_META`（與傳統 [[DS710-SRC-04-Test4]]、[[DS710-SRC-25-Test5]] 的 `generate_event_msg_meta()` 功能相同，但改用 Service Maker 的物件導向 C++ API）。

## 一、Service Maker 外掛的兩段式結構

一個 Service Maker 自訂模組固定拆成兩個檔案：
- **`.hpp`**：實際邏輯，繼承 `deepstream::BufferProbe::IHandler` 系列介面之一，覆寫對應的 `handleData()`/`handleBuffer()` 虛擬函式。
- **`.cpp`**：插件註冊樣板，用 `DS_CUSTOM_PLUGIN_DEFINE`／`DS_CUSTOM_FACTORY_DEFINE_WITH_PARAMS` 巨集把 `.hpp` 定義的類別註冊成一個具名、可在 YAML 設定檔或 Python API 中以字串名稱建立的「factory」。

```cpp
DS_CUSTOM_FACTORY_DEFINE_PARAMS_BEGIN(probe_param_spec)
DS_CUSTOM_FACTORY_DEFINE_PARAM(frame-interval, integer, "frame-interval",
    "frame interval for which to generate message meta", 1)
DS_CUSTOM_FACTORY_DEFINE_PARAMS_END

DS_CUSTOM_PLUGIN_DEFINE(add_message_meta_probe, "Custom probe to add NVDS_META_EVENT_MSG data to buffer", "0.1", "Proprietary")

DS_CUSTOM_FACTORY_DEFINE_WITH_PARAMS(
    "add_message_meta_probe", "message meta adding custom probe factory", "probe",
    "this is a message meta adding custom probe factory", "NVIDIA", "",
    probe_param_spec, BufferProbe, MsgMetaGenerator)
```
`DS_CUSTOM_FACTORY_DEFINE_PARAMS_BEGIN/PARAM/END` 定義一組可在執行期透過 `probe.getProperty("frame-interval", ...)` 讀取的具名屬性（型別、說明文字、預設值一應俱全，概念類似 GObject property），`DS_CUSTOM_FACTORY_DEFINE_WITH_PARAMS` 最後兩個參數 `BufferProbe, MsgMetaGenerator` 指定「這個 factory 產生的物件基底型別是 `BufferProbe`，實際處理邏輯類別是 `MsgMetaGenerator`」，是 Service Maker 外掛系統的標準樣板，本系列 13 個模組的 `.cpp` 檔案都遵循這個固定格式，差異只在介面型別與參數。

## 二、核心邏輯：`MsgMetaGenerator : public BufferProbe::IBatchMetadataOperator`

```cpp
class MsgMetaGenerator : public BufferProbe::IBatchMetadataOperator {
 public:
  virtual probeReturn handleData(BufferProbe& probe, BatchMetadata& data) {
    int frame_interval = 0;
    probe.getProperty("frame-interval", frame_interval);
    FrameMetadata::Iterator frame_itr;
    for (data.initiateIterator(frame_itr); !frame_itr->done(); frame_itr->next()) {
      ObjectMetadata::Iterator obj_itr;
      for ((*frame_itr)->initiateIterator(obj_itr); !obj_itr->done(); obj_itr->next()) {
        if (frames_ % frame_interval == 0) {
          EventMessageUserMetadata event_user_meta;
          if (data.acquire(event_user_meta)) {
            event_user_meta.generate(**obj_itr, **frame_itr);
            (*frame_itr)->append(event_user_meta);
          }
        }
      }
      frames_++;
    }
    return probeReturn::Probe_Ok;
  }
 protected:
  int frames_ = 0;
};
```
`IBatchMetadataOperator::handleData(BufferProbe&, BatchMetadata& data)` 是「讀寫版」的批次 Metadata 處理介面（對應只能讀的 `IBatchMetadataObserver`，見 [[DS710-SM-MOD-03-MeasureFpsProbe]]）。Service Maker 把傳統 DeepStream 巢狀 C 結構的手動走訪（`NvDsMetaList`/`l_frame->next`）包裝成 **C++ 迭代器**：`FrameMetadata::Iterator`／`ObjectMetadata::Iterator` 搭配 `initiateIterator()`/`done()`/`next()`，寫法更接近標準 C++ 容器走訪慣例；`data.acquire(event_user_meta)` 對應傳統 API 的 `nvds_acquire_user_meta_from_pool()`，`event_user_meta.generate(**obj_itr, **frame_itr)` 則把填寫 `NvDsEventMsgMeta` 各欄位（類別、信心值、座標等，見 [[DS710-SRC-04-Test4]] 的 `generate_event_msg_meta()`）封裝成單一物件方法呼叫，省去手動管理 copy/free 函式對的樣板程式碼（物件生命週期由 `EventMessageUserMetadata` 類別內部處理）。

## 三、與傳統 API 寫法的對照

| 傳統 C API（`gstnvdsmeta.h`） | Service Maker C++ API |
|---|---|
| `NvDsMetaList`/`l_frame->next` 手動走訪 | `FrameMetadata::Iterator`/`ObjectMetadata::Iterator` |
| `nvds_acquire_user_meta_from_pool()` | `BatchMetadata::acquire()` |
| 手動填 `NvDsEventMsgMeta` 欄位 + copy/free 函式對 | `EventMessageUserMetadata::generate()` |
| GObject property（`g_object_get/set`） | `probe.getProperty()` + `DS_CUSTOM_FACTORY_DEFINE_PARAM` |

這套對照關係是理解整個 Service Maker 插件系列的關鍵：Service Maker 本質上是在傳統 DeepStream C/GStreamer API 之上加了一層型別安全、RAII、迭代器化的 C++ 封裝，底層行為與 [[DS710-SRC-04-Test4]]、[[DS710-SRC-25-Test5]] 完全一致。

## 相關筆記

- [[DS710-SRC-04-Test4]]
- [[DS710-SRC-25-Test5]]
- [[DS710-SM-MOD-03-MeasureFpsProbe]]
