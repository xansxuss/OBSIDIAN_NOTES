---
title: "DeepStream 8.0 ServiceMaker Plugin 機制"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_service_maker_plugin.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: ServiceMaker plugin/factory 機制、自訂屬性、官方範例 plugin 清單與搜尋路徑
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ServiceMaker
tags:
  - DeepStream
  - ServiceMaker
  - Plugin
  - Cpp
  - NVIDIA
---

ServiceMaker 的 **plugin** 封裝一個特化的 **factory（工廠）**，讓使用者實作的自訂物件能透過標準化的工廠 API 建立。使用者可在 plugin 中以描述性 metadata（名稱、版本、說明等）定義工廠；任何應用程式載入該 plugin 後，就能透過標準工廠 API 建立該自訂物件的實例，達到重用與擴充。

## 入門：建立工廠與 plugin

先實作工廠要建立的自訂物件。範例是簡單的延遲量測 probe：實作 `BufferProbe` 的 `IBufferObserver` 介面，量測並印出每個影格的延遲。

```cpp
class MeasureLatency : public BufferProbe::IBufferObserver {
  public:
    virtual probeReturn handleBuffer(BufferProbe& probe, const Buffer& buffer) {
        auto latency_info = buffer.measureLatency();        // 取得各來源影格延遲
        for (auto& latency : latency_info) {
            cout << "Source id = " << latency.source_id
                 << " Frame_num = " << latency.frame_num
                 << " Frame latency = " << latency.latency << " (ms)" << endl;
        }
        return probeReturn::Probe_Ok;
    }
};
```

接著用 `plugin.h` 中的巨集定義 plugin 與工廠：

```cpp
DS_CUSTOM_PLUGIN_DEFINE(measure_latency_probe, "Custom probe to add measure Latency", "0.1", "Proprietary")
// 定義一個工廠：建立帶有 MeasureLatency 實作的 BufferProbe 實例
DS_CUSTOM_FACTORY_DEFINE(
  "measure_latency_probe",
  "Latency measurement calculating custom probe factory",
  "probe",
  "this is a latency measurement custom probe factory",
  "NVIDIA",
  BufferProbe,
  MeasureLatency
)
```

建置 plugin 的 `CMakeLists.txt`：

```cmake
cmake_minimum_required(VERSION 3.16)
project(Sample)
find_package(nvds_c++ REQUIRED PATHS /opt/nvidia/deepstream/deepstream/service-maker/cmake)
add_library(measure_latency_probe SHARED measure_latency_probe.cpp)
target_link_libraries(measure_latency_probe PRIVATE nvds_service_maker nvds_service_maker_utils)
```

`mkdir build && cd build && cmake .. && make` 建置完成後，任何應用程式都能使用：

```cpp
pipeline.attach("decoder", "measurelatencyprobe", "my probe", "src")
```

## 為 plugin 加入屬性

為提高工廠的重用性，可替工廠產生的物件加上屬性規格：

```cpp
DS_CUSTOM_FACTORY_DEFINE_PARAMS_BEGIN(probe_param_spec)
DS_CUSTOM_FACTORY_DEFINE_PARAM(source-id, integer, "source-id", "sourceid", 0)
DS_CUSTOM_FACTORY_DEFINE_PARAMS_END
```

實作中用 `probe.getProperty("source-size", id)` 取得屬性，就能把延遲計算限制在指定串流（`latency.source_id == id` 時才印出）。應用程式端可指定來源 ID：

```cpp
pipeline.attach("decoder", "measurelatencyprobe", "my probe", "src", "source-id", 1)
```

> 原文範例中屬性名稱不一致（定義為 `source-id`，讀取時寫 `source-size`），這是官方文件的筆誤，實際使用時請讓兩處名稱一致。

## 範例 plugin

位於 `/opt/nvidia/deepstream/deepstream/service-maker/sources/modules`，建置方式：`cmake /opt/nvidia/deepstream/deepstream/service-maker/sources/modules/sample_video_probe && make`。

| 註冊名稱 | 功能 |
| --- | --- |
| `add_message_meta_probe`（Message Metadata Generator） | 建立 buffer probe，產生事件訊息 metadata，供下游 `nvmsgconv` 產生 JSON payload 傳給 Kafka 等訊息代理 |
| `ktti_dump_probe`（KITTI Dump Plugin） | 把物件 metadata 以 KITTI 格式傾印成 txt 檔；參數 `kitti-dir`（儲存路徑，預設 `/tmp/kitti`）。註：註冊名稱依原文為 `ktti_dump_probe`（拼法如此） |
| `measure_fps_probe`（Framerate Measurement） | 量測並印出目前影格率 |
| `measure_latency_probe`（Latency Measurement） | 量測並印出目前影格延遲 |
| `sample_video_probe` | 為下游 `osd` 建立 display metadata 顯示物件計數；參數 `font-size`（整數字型大小） |
| `sample_signal_handler` | 回應 `nvinfer` 的 `model-updated` 信號，模型更新時印出訊息 |
| `sample_video_feeder` | 可附加到 `appsrc`，從檔案把 raw 影像資料注入管線；參數：`location`（來源檔）、`frame-width`、`frame-height`、`format`（RGBA／I420／NV12）、`use-gpu-memory`（True 則複製到 GPU 記憶體）、`use-external-memory`（True 則在管線外配置記憶體） |
| `sample_video_receiver` | 示範如何從 `appsink` 取得 buffer 資料 |
| `smart_recording_action` | 建立可附加到 `nvurisrcbin` 的 signal emitter，觸發與暫停 Smart Record；範例中與遠端 Kafka 伺服器互動，依收到的訊息控制錄影。參數：`proto-lib`（裝置／雲端通訊協定的共享函式庫路徑）、`conn-str`（`ip;port` 連線字串）、`proto-config-file`、`msgconv-config-file`、`topic-list`（要訂閱的 topic 清單） |
| `smart_recording_signal` | 回應 `nvurisrcbin` 的 `sr-done` 信號，簡單印出訊息 |

## Plugin 搜尋路徑

預設在 `/opt/nvidia/deepstream/deepstream/service-maker/sources/modules` 搜尋 plugin；也可用環境變數 `NVDS_MODULE_PATH` 指定自訂路徑，多個路徑以 `:` 分隔。

相關：[[DS800-SM-02-Cpp]]、[[DS800-SM-01-Intro]]。
