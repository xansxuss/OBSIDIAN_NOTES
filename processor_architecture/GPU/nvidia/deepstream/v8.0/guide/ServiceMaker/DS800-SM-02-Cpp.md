---
title: "DeepStream 8.0 ServiceMaker C++ API"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_service_maker_cpp.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: ServiceMaker C++ API：Pipeline/Element/Buffer/Metadata/SourceConfig、CommonFactory 自訂物件與狀態轉換
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ServiceMaker
tags:
  - DeepStream
  - ServiceMaker
  - Cpp
  - Pipeline
  - NVIDIA
---

## 第一個應用程式

先建立 `CMakeLists.txt`：

```cmake
cmake_minimum_required(VERSION 3.16)
project(Sample)
find_package(nvds_service_maker REQUIRED PATHS /opt/nvidia/deepstream/deepstream/service-maker/cmake)
add_executable(my-deepstream-app my_deepstream_app.cpp)
target_link_libraries(my-deepstream-app PRIVATE nvds_service_maker)
```

再寫 `my_deepstream_app.cpp`，建立「來源 → 串流多工 → 推論 → OSD → 顯示」的偵測管線：

```cpp
#include "pipeline.hpp"
#include <iostream>
using namespace deepstream;
#define CONFIG_FILE_PATH "/opt/nvidia/deepstream/deepstream/samples/configs/deepstream-app/config_infer_primary.yml"
int main(int argc, char *argv[])
{
    try {
        Pipeline pipeline("sample-pipeline");        // 建立管線物件
        pipeline.add("nvurisrcbin", "src", "uri", argv[1])   // add(工廠名稱, 實例名稱, 屬性鍵值對...)
                .add("nvstreammux", "mux", "batch-size", 1, "width", 1280, "height", 720)
                .add("nvinferbin", "infer", "config-file-path", CONFIG_FILE_PATH)
                .add("nvosdbin", "osd")
                .add("nveglglessink", "sink")
                // nvstreammux 的輸入是動態 pad，須指定名稱 "sink_%u"
                .link({"src", "mux"}, {"", "sink_%u"}).link("mux","infer", "osd", "sink");
        pipeline.start().wait();                     // 啟動（新執行緒）並等待結束
    } catch (const std::exception &e) {              // 統一以例外處理錯誤
        std::cerr << e.what() << std::endl;
        return -1;
    }
    return 0;
}
```

```bash
mkdir build && cd build && cmake .. && make
./my-deepstream-app file:///opt/nvidia/deepstream/deepstream/samples/streams/sample_720p.mp4
```

此時管線雖在執行，卻拿不到物件資訊。要存取資料，需建立 **buffer probe** 走訪 `nvinfer` 產生的 metadata：

```cpp
class ObjectCounter : public BufferProbe::IBatchMetadataObserver
{
  public:
    ObjectCounter() {}
    virtual ~ObjectCounter() {}
    virtual probeReturn handleData(BufferProbe& probe, const BatchMetadata& data) {
        data.iterate([](const FrameMetadata& frame_data) {          // 逐影格
            auto vehicle_count = 0;
            frame_data.iterate([&](const ObjectMetadata& object_data) {  // 逐物件
                if (object_data.classId() == 0) vehicle_count++;     // 類別 0 視為車輛
            });
            std::cout << "Object Counter: Pad Idx = " << frame_data.padIndex()
                      << " Frame Number = " << frame_data.frameNum()
                      << " Vehicle Count = " << vehicle_count << std::endl;
        });
        return probeReturn::Probe_Ok;
    }
};
// 在啟動前把 probe 掛到名為 "infer" 的元素
pipeline.attach("infer", new BufferProbe("counter", new ObjectCounter));
```

重新編譯執行後，每個影格都會印出車輛數量（如 `Frame Number = 132 Vehicle Count = 7`）。

## 應用程式開發基礎

### Pipeline（管線）

管線是 DeepStream AI 串流應用的基礎：媒體串流經由 buffer 與 metadata 流過相連的功能區塊，管線與其元素自行管理狀態。可用流暢式（fluent）API 加入、設定並連結元素。單一靜態輸入輸出的元素直接 `link("mux", "infer", "osd", "sink")`；有動態或多個輸入輸出時，須額外指定 pad 名稱，如 `link({"src","mux"}, {"", "sink_%u"})`。

管線也可用**宣告式 YAML** 定義，大幅減少程式碼。YAML 以 `deepstream:` 開頭，含兩區段：`nodes`（每項指定 `type`、`name`、`properties`；`type` 對應 DS 外掛的元素名）與 `edges`（key 為來源、value 為目標；來源有多個輸出時要指定輸出名稱）。

```yaml
deepstream:
  nodes:
  - type: nvurisrcbin
    name: src
  - type: nvstreammux
    name: mux
    properties: {batch-size: 1, width: 1280, height: 720}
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

套用 YAML 後，程式碼可大幅簡化：

```cpp
Pipeline pipeline("my-pipeline", "config.yaml");   // 載入 YAML 定義的管線
pipeline["src"].set("uri", argv[1]);               // 以名稱取得元素並設定屬性
pipeline.start().wait();
```

#### 透過設定檔調校管線效能

可從藍圖設計出適合專案的節點與邊，並留意下列參數：

- `batch-size`：影響效能的重要屬性，是 streammux 組成一個 batch 的影格總數，須等於預期餵入管線的最大串流數。
- `batched-push-timeout`：`streammux` 或 `nvmultiurisrcbin` 的屬性，決定在 batch-size 下 streammux 等待收齊影格的時間；會影響影格率，尤其在來源數少於 batch-size 時。
- `buffer-pool-size`：streammux 使用的 buffer pool 數量；若處理延遲長到 pool 在 buffer 被歸還前耗盡，需調整。

多數效能下降來自硬體瓶頸（CPU、GPU 等）。找瓶頸的技巧：把可疑節點的 type 改成 `identity`（等於停用其處理）觀察效能變化。另一類原因是管線未充分平行化，常因某些節點負載不均；在問題節點前插入 `queue` 即可。此外，不必要的縮放是浪費運算，應讓各節點的處理尺寸與輸入／輸出尺寸或模型尺寸一致。

### Element 與 Plugin

Element 是透過各種外掛取得的基本功能區塊（編碼、解碼、前處理、後處理、AI 推論、物件追蹤等）。可用鍵值對或外部設定檔客製化，其輸出（資料 buffer、metadata、訊息）可由應用程式取用。

```cpp
Element streammux("nvstreammux", "mux").set("batch-size", 1, "width", 1280, "height", 720);
// 更實用的做法：透過 Pipeline 加入並設定
pipeline.add("nvstreammux", "mux", "batch-size", 1, "width", 1280, "height", 720);
// 只連結來源的影像輸出到轉換器（"vsrc_%u" 為 nvurisrcbin 的影像輸出）
pipeline.add("nvurisrcbin", "src").add("nvvideoconvert", "converter");
pipeline.link({"src", "converter"}, {"vsrc_%u", ""});
```

### Buffer

Buffer 是流經管線資料片段的包裝物件。唯讀 buffer 用 `read` 搭配自訂可呼叫物件處理資料；可讀寫 buffer 做法類似，並能修改資料。實作 `BufferProbe::IBufferObserver` 的 `handleBuffer`，把一般 `Buffer` 轉成 `VideoBuffer` 後，就能以影像格式處理資料，`read` 的回呼會收到資料指標與大小，回傳已處理的位元組數。

### Metadata

AI 推論管線的推論結果通常以 metadata 傳遞。目前支援的 metadata 類別：

| 類別 | 說明 |
| --- | --- |
| `MetaData` | 所有 metadata 的基底類別 |
| `BatchMetaData` | 由 nvstreammux 建立，是所有其他 metadata 的根，可走訪批次中的 FrameMetaData 與 DisplayMetadata |
| `FrameMetaData` | 與特定影格相關，可在 BatchMetaData 內走訪 |
| `RoiMetadata` | 描述感興趣區域（ROI） |
| `UserMetaData` | 使用者自訂 metadata |
| `ObjectMetadata` | 描述偵測到的物件，可在 FrameMetaData 內走訪 |
| `ClassifierMetadata` | 物件的分類資訊，可在 ObjectMetadata 或 RoiMetaData 內走訪 |
| `DisplayMetadata` | 描述顯示屬性，供 `nvdsosd` 在影格上繪製形狀與文字 |
| `EventMessageUserMetadata` | 產生事件訊息用的 user metadata，附加到 FrameMetaData 後由下游 message converter 取用 |
| `PreprocessBatchUserMetadata` | 描述一批影格的前處理結果 |
| `TensorOutputUserMetadata` | 描述模型輸出 tensor，可在 FrameMetaData 或 RoiMetaData 內走訪 |
| `SegmentationUserMetadata` | 描述影格的分割結果 |
| `ObjectVisibilityUserMetadata` | 含代表物件可見度的 float |
| `ObjectImageFootLocationUserMetadata` | 含物件腳點位置的一對 float |
| `TrackerPastFrameUserMetadata` | 帶有追蹤器的過去影格資訊 |

### SourceConfig

從 YAML 載入來源設定的便利工具，可為來源附加額外資訊並建立多來源清單：

```yaml
source-list:
- uri: "file:///opt/nvidia/deepstream/deepstream/samples/streams/sample_1080p_h264.mp4"
  sensor-id: UniqueSensorId1
  sensor-name: UniqueSensorName1
source-config:
    source-bin: "nvmultiurisrcbin"
    properties: {ip-address: "localhost", port: 7000, batched-push-timeout: 33000, live-source: true,
                 width: 1920, height: 1080, file-loop: true, max-batch-size: 16}
```

`source-list` 每項定義 `uri`、`sensor-id`、`sensor-name`；`source-config` 定義來源節點的類型與屬性（`properties` 必須與節點類型一致）。串流數量大且執行期會變動時，把來源設定與管線定義分開會更清楚，但仍由開發者決定。

### CameraConfig

從 YAML 載入相機設定（V4L2／CSI）：`camera-list` 每項指定 `camera-type`、`camera-width`、`camera-height`、`camera-fps-n`、`camera-fps-d`；CSI 相機另加 `camera-csi-sensor-id`，V4L2 相機另加 `camera-v4l2-dev-node`。

### CommonFactory 與自訂物件

應用程式可用自訂物件存取特定元素的處理結果；自訂物件可直接 `new`，再以 `attach` 方法附加到指定元素上。附加之後，該元素會接管自訂物件的生命週期。

| 自訂物件 | 說明 |
| --- | --- |
| `BufferProbe` | 取得管線內的輸出 buffer；介面：`IBufferObserver`（唯讀存取 buffer）、`IBufferOperator`（可讀寫 buffer）、`IBatchMetadataObserver`（唯讀 batch metadata）、`IBatchMetadataOperator`（可讀寫 batch metadata） |
| `SignalHandler` | 處理元素發出的信號，通知觀察者特定事件；附加到元素後會即時回應 |
| `DataFeeder` | 附加在元素上，擷取如 `appsrc` 的 `need-data`、`enough-data` 等資料請求信號，供應用程式餵入資料 |
| `DataReceiver` | 擷取如 `appsink` 的 `new-sample` 等資料就緒信號，讓應用程式接收輸出資料 |
| `SignalEmitter` | 負責發出（而非處理）信號；元素希望由外部驅動某些行為時接受 emitter |

### 狀態轉換

- `pipeline.start()`：在新執行緒把管線轉到 playing；`pipeline.prepare()` 則在同一執行緒把管線設為 paused，適合多管線情境（各管線的狀態可先準備好）。
- `pipeline.activate()`：在 `prepare()` 之後，於新執行緒從 paused 轉到 playing，讓多條管線能同時開始。
- `pipeline.wait()`：join 由 `activate()`／`start()` 建立的執行緒，在 start 或 prepare/activate 之後都必須呼叫，讓目前執行緒暫停到管線處理完。
- `pipeline.stop()`：回到 idle 狀態。

| 流程 | 狀態轉換 |
| --- | --- |
| Start | idle → running |
| Prepare + Activate | idle → paused → running |
| Stop | → idle |

Sample Test 5 應用程式示範這些 API 的用法。範例應用位於 `/opt/nvidia/deepstream/deepstream/service-maker/sources/apps/cpp/`，建置：`cmake /opt/nvidia/deepstream/deepstream/service-maker/sources/apps/cpp/deepstream_test1_app && make`。

## 子章節

- [[DS800-SM-07-Python-AdvancedFeatures]]
- [[DS800-SM-08-Python-Migration]]
- [[DS800-SM-09-Plugin]]
