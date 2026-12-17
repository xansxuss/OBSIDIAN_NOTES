---
title: "DeepStream 8.0 ServiceMaker Python Pipeline API"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_service_maker_python_into_to_pipeline_api.html
author: NVIDIA
published: 2025-01-01
created: 2026-11-20
description: Python Pipeline API 進階管線建構介面，直接對應 C++ API，支援程式碼與 YAML 兩種建構方式
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ServiceMaker
tags:
  - DeepStream
  - ServiceMaker
  - PipelineAPI
  - Python
  - pyservicemaker
---

## 概覽

Python Pipeline API 是 C++ API 的直接綁定，專為熟悉 DeepStream SDK 的進階開發者設計。與 C++ 工作流程相同，但省去 Makefile 與編譯步驟。

```python
from pyservicemaker import Pipeline

pipeline = Pipeline("sample-pipeline")
pipeline.add("nvurisrcbin", "src", {"uri": sys.argv[1]})
pipeline.add("nvstreammux", "mux", {"batch-size": 1, "width": 1280, "height": 720})
pipeline.add("nvinferbin", "infer", {"config-file-path": CONFIG_FILE_PATH})
pipeline.add("nvosdbin", "osd").add("nveglglessink", "sink")
pipeline.link(("src", "mux"), ("", "sink_%u")).link("mux", "infer", "osd", "sink")
pipeline.start().wait()
```

---

## Pipeline 類別建構

### 程式碼建構

```python
from pyservicemaker import Pipeline
pipeline = Pipeline("my-pipeline")
```

### YAML 設定檔建構

```python
pipeline = Pipeline(name="my-pipeline", config_file="my_config.yaml")
```

#### YAML 格式

```yaml
deepstream:
  nodes:
    - type: nvurisrcbin       # Element 工廠名稱
      name: src               # 節點參考名稱
      properties:
          uri: file:///opt/nvidia/deepstream/deepstream/samples/streams/sample_1080p_h264.mp4
    - type: nvstreammux
      name: mux
      properties:
        batch-size: 1
        width: 1280
        height: 720
    - type: nvinferbin
      name: infer
      properties:
        config-file-path: /path/to/config.yml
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

---

## API 方法

### add — 加入元素

```python
pipeline.add(element_type, node_name, properties={})
```

| 參數 | 說明 |
|------|------|
| `element_type` | GStreamer Element 工廠名稱（如 `nvurisrcbin`） |
| `node_name` | 後續 `link` 與 `attach` 使用的參考名稱 |
| `properties` | 屬性字典，對應 DS Plugin 文件 |

- 可鏈式呼叫：`.add(...).add(...)`
- 屬性可用 `gst-inspect-1.0 <element>` 查詢

```python
pipeline.add("nvosdbin", "osd").add("nveglglessink", "sink")
```

---

### link — 連結元素

**循序連結**

```python
pipeline.link("mux", "infer", "osd", "sink")
```

**含 Pad 規格的連結**（動態 pad 或 request pad）

```python
pipeline.link(("src", "mux"), ("", "sink_%u"))
```

- 元組格式：`(來源節點, 目標節點)`，`""` 表示預設 pad
- `sink_%u`：nvstreammux 的 request pad 模板
- 可鏈式呼叫

---

### start / wait — 啟動與等待

```python
pipeline.start().wait()
```

- `start()`：啟動管線
- `wait()`：阻塞直到串流結束

---

### attach — 掛載探針

**Python 探針**

```python
pipeline.attach("infer", Probe("counter", ObjectCounterMarker()))
```

**共享函式庫探針**

```python
pipeline.attach("infer", "sample_video_probe", "my_probe")
```

> `attach` 需在 `start()` 之前呼叫。

---

## BatchMetadataOperator — 批次 Metadata 處理

自訂 `BatchMetadataOperator` 子類別以處理每個批次的 metadata：

```python
from pyservicemaker import BatchMetadataOperator

class ObjectCounterMarker(BatchMetadataOperator):
    def handle_metadata(self, batch_meta):
        for frame_meta in batch_meta.frame_items:
            count = 0
            for obj_meta in frame_meta.object_items:
                count += 1
            print(f"Frame {frame_meta.frame_number}: {count} objects")
        return True
```

### 重要欄位

| 物件 | 欄位 | 說明 |
|------|------|------|
| `frame_meta` | `frame_number` | 影格編號 |
| `frame_meta` | `pad_index` | 來源串流索引 |
| `obj_meta` | `class_id` | 偵測類別 ID |

### OSD 文字覆蓋

```python
display_meta = batch_meta.acquire_display_meta()
text = osd.Text(x=10, y=10, text="Object Count: 5",
                font_size=15, font_color=(1,1,0,1))
display_meta.add_text(text)
frame_meta.append(display_meta)
```

---

## 範例應用程式

位於 `apps/python/pipeline_api/`：

| 應用程式 | 說明 |
|----------|------|
| `deepstream_test1_app` | 單路推論（nvinfer 或 nvinferserver） |
| `deepstream_test2_app` | 串聯推論 + nvtracker + 次要分類器 |
| `deepstream_test3_app` | 多路來源、批次處理、串流 metadata |
| `deepstream_test4_app` | 訊息轉換與 Broker（nvmsgconv、nvmsgbroker） |
| `deepstream_test5_app` | 多階段 AI + Kafka + 動態來源（nvmultiurisrcbin）+ 多管線 |
| `deepstream_appsrc_test_app` | 自訂 BufferProvider / BufferRetriever（僅 x86） |
| `deepstream_kafka_test_app` | 推論資料送至 Kafka |
| `deepstream_3d_action_recognition_app` | 3D / 2D 動作辨識 + 自訂前處理 |
| `deepstream_sr_test_app` | 事件驅動智慧錄影 + Kafka |

---

## 與 Flow API 比較

| 面向 | Flow API | Pipeline API |
|------|----------|--------------|
| 目標族群 | 初學者 / 快速原型 | 熟悉 DS SDK 的進階開發者 |
| 抽象程度 | 高，細節全部隱藏 | 低，直接操作 Element |
| 彈性 | 預設流程，有限客製 | 完全控制，可任意配置 |
| 設定方式 | 鏈式 Python API | Python + YAML |
| 編譯需求 | 不需要 | 不需要 |
