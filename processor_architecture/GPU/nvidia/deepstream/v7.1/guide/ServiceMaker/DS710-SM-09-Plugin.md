---
title: DeepStream 7.1 Service Maker 插件（Factory / Plugin）
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_service_maker_plugin.html
author: NVIDIA
published:
created: 2026-11-23
description: Service Maker 插件：以 DS_CUSTOM_PLUGIN/FACTORY 巨集封裝自訂物件、屬性定義、搜尋路徑 NVDS_MODULE_PATH 與 13 個內建範例插件（已對照本機原始碼校正）。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ServiceMaker
tags:
  - DeepStream
  - deepstream-7.1
  - ServiceMaker
  - plugin
---

# DeepStream 7.1 Service Maker 插件（Factory / Plugin）

> 本篇已依 `/opt/nvidia/deepstream/deepstream-7.1/service-maker/includes/plugin.h` 與 `service-maker/sources/modules/` 下實際原始碼校正，不再是依官方頁面重建的推測內容。

## 一、概念

- **插件**封裝一個自訂 **factory**，透過標準 factory API 建立使用者自訂物件
- factory 可帶名稱、版本、描述等 metadata
- 載入插件後，任何應用都能建立該物件 → 跨應用重用（例：物件計數器、延遲量測）

> 注意：這裡的「插件」是 Service Maker runtime module（`.so`），不是 GStreamer 插件。

## 二、巨集（`plugin.h`）

| 巨集 | 參數 | 作用 |
|------|------|------|
| `DS_CUSTOM_PLUGIN_DEFINE(name, description, version, license)` | 插件名、描述、版本字串、授權類型 | 註冊插件：產生 `gst_plugin_##name##_get_desc()`，回傳 `ds_stub_define_custom_plugin(...)` |
| `DS_CUSTOM_FACTORY_DEFINE_FULL(factory_name, long_name, klass, description, author, signals, param_spec, object_class, ...)` | 完整版，最後 `...` 為建構 `object_class` 的額外參數 | 產生 `object_class##Factory` 類別（繼承 `CustomFactory`）、`get_custom_factory_info()`、`get_custom_factory_product_param_spec()`、`register_component_factory()` |
| `DS_CUSTOM_FACTORY_DEFINE_WITH_PARAMS(..., object_class, implementation)` | 比 FULL 少了 `...`，固定以 `new implementation` 建構 | 需要自訂屬性（`param_spec`）但不需訊號時使用 |
| `DS_CUSTOM_FACTORY_DEFINE_WITH_SIGNALS(..., object_class, implementation)` | 同上，`param_spec` 固定為空字串 `""` | 需要訊號（`signals`）但不需屬性時使用 |
| `DS_CUSTOM_FACTORY_DEFINE(factory_name, long_name, klass, description, author, object_class, implementation)` | 最簡版，`signals`/`param_spec` 皆固定為空 | 無自訂屬性、無訊號的最簡單 factory（如 `measure_latency_probe`） |
| `DS_CUSTOM_FACTORY_DEFINE_PARAMS_BEGIN(param_spec)` / `DS_CUSTOM_FACTORY_DEFINE_PARAM(name, type, brief, description, default_value)` / `DS_CUSTOM_FACTORY_DEFINE_PARAMS_END` | — | 以字串陣列形式宣告可設定屬性，組成 JSON 風格的 `param_spec` 字串 |

## 三、範例：延遲量測 probe（`measure_latency_probe`，原始碼逐字核對）

```cpp
// measure_latency_probe.hpp
#include "buffer_probe.hpp"

namespace deepstream {

class NvDsMeasureLatency : public BufferProbe::IBufferObserver {
 public:
  virtual probeReturn handleBuffer(BufferProbe& probe, const Buffer& buffer) {
    auto latency_info = buffer.measureLatency();
    for (auto& latency : latency_info) {
      std::cout << "Source id = " << latency.source_id
          << " Frame_num = " << latency.frame_num
          << " Frame latency = " << latency.latency << " (ms)"
          << std::endl;
    }
    return probeReturn::Probe_Ok;
  }
};

}
```

```cpp
// measure_latency_probe.cpp
#include "plugin.h"
#include "custom_factory.hpp"
#include "common_factory.hpp"
#include "measure_latency_probe.hpp"

using namespace deepstream;

#define FACTORY_NAME "measure_latency_probe"

DS_CUSTOM_PLUGIN_DEFINE(
    measure_latency_probe,
    "Custom probe to add measure Latency",
    "0.1",
    "Proprietary")

DS_CUSTOM_FACTORY_DEFINE(
  FACTORY_NAME,
  "Latency measurement calculating custom probe factory",
  "probe",
  "this is a latency measurement custom probe factory",
  "NVIDIA",
  BufferProbe,
  NvDsMeasureLatency
)
```

這支範例沒有自訂屬性也沒有訊號，所以用最簡版的 `DS_CUSTOM_FACTORY_DEFINE`（只傳 `object_class` 與 `implementation` 兩個類別名，底層固定展開為 `new implementation(...)`）。

### CMakeLists.txt（實際內容）

```cmake
cmake_minimum_required(VERSION 3.16)

project(Sample)
find_package(nvds_service_maker REQUIRED PATHS /opt/nvidia/deepstream/deepstream/service-maker/cmake)

add_library(measure_latency_probe SHARED measure_latency_probe.cpp)
target_link_libraries(measure_latency_probe PRIVATE  nvds_service_maker nvds_service_maker_utils)
```

```bash
mkdir build && cd build && cmake .. && make
```

## 四、在應用中使用

```cpp
// attach(元件名, factory 註冊名, 實例名, pad, 屬性鍵, 值...)
pipeline.attach("decoder", "measure_latency_probe", "my probe", "src", "source-id", 1);
```

```python
pipeline.attach("infer", "measure_latency_probe", "my_probe")
```

## 五、搜尋路徑

| 類型 | 路徑 |
|------|------|
| 預設 | `/opt/nvidia/deepstream/deepstream/service-maker/sources/modules` |
| 自訂 | 環境變數 `NVDS_MODULE_PATH`，多路徑以 `:` 分隔 |

```bash
export NVDS_MODULE_PATH=/home/user/sm_modules:/opt/my_modules
```

## 六、內建範例插件（對照 `service-maker/sources/modules/` 實際 13 個子目錄）

| 註冊名 | 基底類別 | 用途 | 參數 |
|--------|----------|------|------|
| `add_message_meta_probe` | `BufferProbe` | 產生事件訊息 metadata 給 nvmsgconv | — |
| `ensemble_render` | `DataReceiver` | 讀取 DS3D datamap 並透過自訂 renderer 顯示推論結果；`new-sample` 訊號觸發 | `config-path` |
| `kitti_dump_probe` | `BufferProbe` | 物件 metadata 以 KITTI 格式寫檔 | `kitti-dir`（預設 `/tmp/kitti`） |
| `lidar_feeder` | `DataFeeder` | 從設定檔指定的資料來源讀取 LiDAR 資料並以 DS3D datamap 注入 appsrc；`need-data`/`enough-data` 訊號 | `config-path` |
| `measure_fps_probe` | `BufferProbe` | 量測並印出幀率 | — |
| `measure_latency_probe` | `BufferProbe` | 量測並印出幀延遲（見上方範例） | — |
| `resnet_tensor_parser` | `BufferProbe` | 自訂 ResNet tensor-meta 解析：DBSCAN 聚類後產生物件 metadata | `network-width`(960)、`network-height`(544)、`stream-width`(960)、`stream-height`(544)、`num-classes`(4) |
| `sample_video_probe` | `BufferProbe` | 建立 display meta 讓 OSD 顯示物件計數 | `font-size` |
| `sample_signal_handler` | — | nvinfer 發出 `model-updated` 時印訊息 | — |
| `sample_video_feeder` | `DataFeeder` | 從檔案讀 raw 影像注入 appsrc | `location`、`frame-width`、`frame-height`、`format`（RGBA/I420/NV12）、`use-gpu-memory`、`use-external-memory` |
| `sample_video_receiver` | `DataReceiver` | 從 appsink 取 buffer 資料 | — |
| `smart_recording_action` | — | 依 Kafka 訊息觸發 / 暫停 nvurisrcbin 智慧錄影 | `proto-lib`、`conn-str`、`proto-config-file`、`msgconv-config-file`、`topic-list` |
| `smart_recording_signal` | — | nvurisrcbin 發出 `sr-done` 時印訊息 | — |

> `ensemble_render`、`lidar_feeder`、`resnet_tensor_parser` 三個模組在官方網頁版文件中未列出，是本機 SDK 實際安裝才看得到的額外範例；`ensemble_render`/`lidar_feeder` 皆依賴 DS3D（`ds3d/gst/nvds3d_gst_plugin.h`）的 `GuardDataRender`/`GuardDataLoader`，屬於 3D 感測器融合情境專用的 Service Maker 插件。

編譯範例插件：

```bash
cd /opt/nvidia/deepstream/deepstream/service-maker/sources/modules/sample_video_probe
mkdir build && cd build && cmake .. && make
```

## 相關筆記

- [[DS710-SM-02-Cpp]] — attach 與 CommonFactory
- [[DS710-SM-07-Python-AdvancedFeatures]] — Python 端 CommonFactory
- [[DS710-KF-01-3D-Sensor-Fusion]] — ensemble_render / lidar_feeder 所屬的 3D 感測器融合情境
