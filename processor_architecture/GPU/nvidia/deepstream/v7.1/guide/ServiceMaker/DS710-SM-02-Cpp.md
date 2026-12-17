---
title: DeepStream 7.1 Service Maker for C/C++ Developers
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_service_maker_cpp.html
author: NVIDIA
published:
created: 2026-11-23
description: Service Maker C++ API：CMake 建置、Pipeline/Element/Buffer/BufferProbe/Metadata 類別、YAML 管線、SourceConfig、DataFeeder/DataReceiver 與傳統應用遷移。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ServiceMaker
tags:
  - DeepStream
  - deepstream-7.1
  - ServiceMaker
  - Cpp
---

# DeepStream 7.1 Service Maker for C/C++ Developers

## 一、建置設定（CMakeLists.txt）

```cmake
cmake_minimum_required(VERSION 3.16)
project(Sample)
find_package(nvds_service_maker REQUIRED PATHS /opt/nvidia/deepstream/deepstream/service-maker/cmake)

add_executable(my-deepstream-app my_deepstream_app.cpp)
target_link_libraries(my-deepstream-app PRIVATE nvds_service_maker)
```

```bash
mkdir build && cd build && cmake .. && make
./my-deepstream-app file:///opt/nvidia/deepstream/deepstream/samples/streams/sample_720p.mp4
```

## 二、第一個應用：物件偵測管線

```cpp
#include "pipeline.hpp"
#include <iostream>

using namespace deepstream;
#define CONFIG_FILE_PATH "/opt/nvidia/deepstream/deepstream/samples/configs/deepstream-app/config_infer_primary.yml"

int main(int argc, char *argv[])
{
    try {
        Pipeline pipeline("sample-pipeline");
        pipeline.add("nvurisrcbin", "src", "uri", argv[1])                 // 來源
                .add("nvstreammux", "mux", "batch-size", 1, "width", 1280, "height", 720)
                .add("nvinferbin", "infer", "config-file-path", CONFIG_FILE_PATH)
                .add("nvosdbin", "osd")
                .add("nveglglessink", "sink")
                .link({"src", "mux"}, {"", "sink_%u"})                     // 動態 pad：指定 pad 名稱
                .link("mux", "infer", "osd", "sink");                       // 依序串接
        pipeline.start().wait();                                            // start 在新執行緒執行
    } catch (const std::exception &e) {
        std::cerr << e.what() << std::endl;                                 // 統一以例外回報錯誤
        return -1;
    }
    return 0;
}
```

**邏輯說明**
- `add(工廠名, 實例名, 屬性鍵, 值, ...)`：建立元件並設定屬性，回傳 Pipeline 參考可鏈式呼叫
- `link({"src","mux"}, {"", "sink_%u"})`：`nvstreammux` 的 sink pad 是 request pad，需明確指定 pad 樣板；空字串代表自動選 src pad
- `link("mux","infer","osd","sink")`：靜態 pad 直接依序串接

### 加上 metadata probe（物件計數）

```cpp
class ObjectCounter : public BufferProbe::IBatchMetadataObserver {
public:
    virtual probeReturn handleData(BufferProbe& probe, const BatchMetadata& data) {
        data.iterate([](const FrameMetadata& frame) {
            int count = 0;
            frame.iterate([&](const ObjectMetadata& obj) {
                if (obj.classId() == 0) count++;              // class 0 = 車輛
            });
            std::cout << "Pad=" << frame.padIndex()
                      << " Frame=" << frame.frameNum()
                      << " Vehicles=" << count << std::endl;
        });
        return probeReturn::Probe_Ok;
    }
};

// start 前掛到推論元件
pipeline.attach("infer", new BufferProbe("counter", new ObjectCounter));
```

> 透過 `attach` 掛上的自訂物件**由所屬元件接管生命週期**，應用程式不要自行 delete。

## 三、主要類別

| 類別 | 主要方法 / 介面 | 用途 |
|------|----------------|------|
| `Pipeline` | `add`、`link`、`attach`、`start`、`prepare`、`activate`、`wait`、`stop`、`operator[]` | 建構與控制管線；`start()` 於新執行緒執行 |
| `Element` | `set` | 依插件名建立並設定單一元件 |
| `Buffer` / `VideoBuffer` | `read` | 讀取 buffer 資料（亦支援讀寫） |
| `BufferProbe` | `IBufferObserver`、`IBufferOperator`、`IBatchMetadataObserver`、`IBatchMetadataOperator` | 觀察或修改 buffer / metadata |
| `BatchMetadata` | `iterate` | metadata 根節點，迭代幀 |
| `FrameMetadata` | `iterate`、`padIndex`、`frameNum` | 單幀 metadata，迭代物件 |
| `ObjectMetadata` | `classId` | 偵測物件，下掛分類器 metadata |
| 訊號 | `DataFeeder`、`DataReceiver`、`SignalEmitter` | appsrc 資料請求 / appsink 新樣本 / 外部觸發元件動作 |

### BufferProbe 介面

| 介面 | 方法 | 權限 |
|------|------|------|
| `IBufferObserver` | `handleBuffer` | buffer 唯讀 |
| `IBufferOperator` | `handleBuffer` | buffer 讀寫 |
| `IBatchMetadataObserver` | `handleMetadata` | metadata 唯讀 |
| `IBatchMetadataOperator` | `handleMetadata` | metadata 讀寫 |

### Metadata 類別

| 類別 | 說明 |
|------|------|
| `MetaData` | 所有 metadata 基底 |
| `BatchMetaData` | nvstreammux 建立的根節點；迭代 FrameMetaData、DisplayMetadata |
| `FrameMetaData` | 單一影像幀 |
| `ObjectMetadata` | 偵測物件 |
| `ClassifierMetadata` | 物件分類資訊 |
| `DisplayMetadata` | nvdsosd 繪圖用（形狀、文字） |
| `UserMetaData` | 使用者自訂 |
| `EventMessageUserMetadata` | 事件訊息，掛到 FrameMetaData 後由下游 msgconv 使用 |

> DS 7.1 新增：Service Maker C++ API 可**存取 tensor metadata**（見 [[DS710-RN]]；本頁未詳述）。

### Buffer 讀取範例

```cpp
class SampleBufferObserver : public BufferProbe::IBufferObserver {
public:
    virtual probeReturn handleBuffer(BufferProbe& probe, const Buffer& buffer) {
        VideoBuffer video_buffer = buffer;                 // 轉為影像 buffer 以正確格式讀取
        video_buffer.read([](const void* data, size_t size) -> size_t {
            const unsigned char* p = (const unsigned char*) data;
            for (auto q = p; q < p + size; q++) { /* 檢視資料 */ }
            return size;
        });
        return probeReturn::Probe_Ok;
    }
};
```

> 官方範例 lambda 誤用未定義的 `byte` 擷取、且缺少 return，上方已修正。

## 四、YAML 管線設定

```yaml
deepstream:
  nodes:
  - type: nvurisrcbin
    name: src
  - type: nvstreammux
    name: mux
    properties:
      batch-size: 1
      width: 1280
      height: 720
  - type: nvinferbin
    name: infer
    properties:
      config-file-path: /opt/nvidia/deepstream/deepstream/samples/configs/deepstream-app/config_infer_primary.yml
  - type: nvosdbin
    name: osd
  - type: nveglglessink
    name: sink
  edges:
    src: mux
    mux: infer
    infer: osd
    osd: sink
```

```cpp
Pipeline pipeline("my-pipeline", "config.yaml");
pipeline["src"].set("uri", argv[1]);
pipeline.start().wait();
```

### 調校建議

- `batch-size` 對應最大串流數；用 `nvmultiurisrcbin` 時設 `max-batch-size`
- `batched-push-timeout`、`buffer-pool-size`（上限 16）影響幀率與延遲
- 找瓶頸：把可疑節點 type 換成 `identity` 重測；在過載節點前插 `queue` 提升平行度

## 五、SourceConfig（來源設定 YAML）

```yaml
source-list:
- uri: "file:///opt/nvidia/deepstream/deepstream/samples/streams/sample_1080p_h264.mp4"
  sensor-id: UniqueSensorId1
  sensor-name: UniqueSensorName1
- uri: "file:///opt/nvidia/deepstream/deepstream/samples/streams/sample_1080p_h265.mp4"
  sensor-id: UniqueSensorId2
  sensor-name: UniqueSensorName2
source-config:
  source-bin: "nvmultiurisrcbin"
  properties:
    ip-address: "localhost"
    port: 7000
    batched-push-timeout: 33000
    live-source: true
    width: 1920
    height: 1080
    file-loop: true
    max-batch-size: 16
```

| 區段 | 內容 |
|------|------|
| `source-list` | 每項 `uri`、`sensor-id`、`sensor-name` |
| `source-config` | 來源節點類型 `source-bin` 與其 `properties`（需符合該類型） |

## 六、CommonFactory 與自訂物件

- 應用程式內自訂物件：直接 `new`
- 插件中實作的物件：透過 **common factory** 介面建立（見 [[DS710-SM-09-Plugin]]）
- `attach` 加入管線，元件接管生命週期

## 七、訊號處理

| 類別 | 訊號 | 用途 |
|------|------|------|
| `DataFeeder` | appsrc `need-data` / `enough-data` | 執行期注入資料 |
| `DataReceiver` | appsink `new-sample` | 執行期取得處理後資料 |
| `SignalEmitter` | — | 外部觸發元件動作 |

## 八、範例程式

位置：`/opt/nvidia/deepstream/deepstream/service-maker/sources/apps`

```bash
cmake /opt/nvidia/deepstream/deepstream/service-maker/sources/apps/deepstream_test1_app && make
```

## 九、傳統 DeepStream 應用遷移（C++）

| 傳統設定 | Service Maker 對應 |
|----------|-------------------|
| 全域參數 | 部分改命令列（例 test5 `--perf-measurement-interval-sec 5`）；部分改為模組屬性（例 `kitti-dump` → `kitti_dump_probe` 的 `kitti-dir`） |
| `primary-gie`、`secondary-gie`、`tracker`、`tiled-display`、`osd` | 圖形化 YAML 中各元件屬性 |
| `sourceX`、`streammux`、`source-list`、`source-attr-all` | 拆到獨立來源設定檔（`source-list` + `source-config`） |
| sink | Fakesink、Display、File、UDP、MsgConvBroker 皆以 nodes/edges 定義 |

```yaml
- type: kitti_dump_probe.kitti_dump_probe
  name: kitti_dump
  properties:
    kitti-dir: '/tmp'
```

## 相關筆記

- [[DS710-SM-01-Intro]]
- [[DS710-SM-09-Plugin]] — 插件與 factory
- [[DS800-ServiceMaker-Python-PipelineAPI]] — DS 8.0 對照
