---
title: DeepStream 7.1 Service Maker Python Pipeline API
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_service_maker_python_into_to_pipeline_api.html
author: NVIDIA
published:
created: 2026-11-23
description: Python Pipeline API：add / link / attach / start / wait、BatchMetadataOperator 物件計數與 OSD 疊字、YAML 建構與 7 個範例應用。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ServiceMaker
tags:
  - DeepStream
  - deepstream-7.1
  - pyservicemaker
  - PipelineAPI
---

# DeepStream 7.1 Service Maker Python Pipeline API

## 一、最小管線

```python
from pyservicemaker import Pipeline
import sys

CONFIG_FILE_PATH = "/opt/nvidia/deepstream/deepstream/samples/configs/deepstream-app/config_infer_primary.yml"

if __name__ == '__main__':
    pipeline = Pipeline("sample-pipeline")
    pipeline.add("nvurisrcbin", "src", {"uri": sys.argv[1]})
    pipeline.add("nvstreammux", "mux", {"batch-size": 1, "width": 1280, "height": 720})
    pipeline.add("nvinferbin", "infer", {"config-file-path": CONFIG_FILE_PATH})
    pipeline.add("nvosdbin", "osd").add("nveglglessink", "sink")
    pipeline.link(("src", "mux"), ("", "sink_%u")).link("mux", "infer", "osd", "sink")
    pipeline.start().wait()
```

> 與 C++ 差異：Python 不需編譯；`add` 屬性以 **dict** 傳入（C++ 為尾隨 key, value 參數）。

## 二、方法

| 方法 | 說明 |
|------|------|
| `add(工廠名, 節點名, {屬性})` | 加入元件；屬性可查 `gst-inspect-1.0 <factory>` |
| `link("a","b","c")` | 依序串接 |
| `link(("src","mux"), ("", "sink_%u"))` | 兩兩串接並指定 src / sink pad（動態 pad 必用） |
| `attach("infer", Probe(...))` | 掛 Python probe |
| `attach("infer", "sample_video_probe", "my_probe")` | 掛共享函式庫中的 probe（模組名, 實例名） |
| `start().wait()` | 啟動並等待串流結束 |

## 三、BatchMetadataOperator：物件計數 + OSD 疊字

```python
from pyservicemaker import BatchMetadataOperator, Probe, osd

class ObjectCounterMarker(BatchMetadataOperator):
    def handle_metadata(self, batch_meta):
        for frame_meta in batch_meta.frame_items:          # 迭代批次中每一幀
            vehicle_count = person_count = 0
            for object_meta in frame_meta.object_items:     # 迭代該幀物件
                if object_meta.class_id == 0:
                    vehicle_count += 1
                elif object_meta.class_id == 2:
                    person_count += 1
            print(f"Pad={frame_meta.pad_index} Frame={frame_meta.frame_number} "
                  f"Vehicle={vehicle_count} Person={person_count}")

            # 建立 display meta 疊字
            display_meta = batch_meta.acquire_display_meta()
            label = osd.Text()
            label.display_text = f"Person={person_count},Vehicle={vehicle_count}".encode('ascii')
            label.x_offset, label.y_offset = 10, 12
            label.font.name = osd.FontFamily.Serif
            label.font.size = 12
            label.font.color = osd.Color(1.0, 1.0, 1.0, 1.0)
            label.set_bg_color = True
            label.bg_color = osd.Color(0.0, 0.0, 0.0, 1.0)
            display_meta.add_text(label)
            frame_meta.append(display_meta)                 # 掛回幀，交給 osd 繪製

pipeline.attach("infer", Probe("counter", ObjectCounterMarker()))
```

輸出範例：
```
Object Counter: Pad Idx=0,Frame Number=0,Vehicle Count=12, Person Count=6
```

## 四、YAML 建構

YAML 規格與 C++ 相同（見 [[DS710-SM-02-Cpp]]）：

```python
Pipeline(name="sample-pipeline", config_file="my_config.yaml").start().wait()
```

## 五、範例應用（`service-maker/sources/` 下）

| 範例 | 路徑 | 說明 |
|------|------|------|
| test1 | `apps/python/pipeline_api/deepstream_test1_app` | 單路 H.264 + trafficcamnet ONNX 主偵測 |
| test2 | `.../deepstream_test2_app` | 串接推論：偵測 → 追蹤 → 兩個次級分類（車廠、車型） |
| test3 | `.../deepstream_test3_app` | 多來源（RTSP / 檔案）批次 + 串流 metadata |
| test4 | `.../deepstream_test4_app` | 加 msgconv / msgbroker，產生車、人事件訊息 |
| test5 | `.../deepstream_test5_app` | 多路 + 設定檔指定 broker（Kafka、Azure）+ nvmultiurisrcbin 動態來源 |
| appsrc / appsink | `.../deepstream_appsrc_test_app` | 自訂 BufferProvider 注入、BufferRetriever 取出 |
| Kafka 自訂資料 | `.../deepstream_kafka_test_app` | 推論資料直接送 Kafka |

## 相關筆記

- [[DS710-SM-07-Python-AdvancedFeatures]]
- [[DS800-ServiceMaker-Python-PipelineAPI]] — DS 8.0 版本（9 個範例）
