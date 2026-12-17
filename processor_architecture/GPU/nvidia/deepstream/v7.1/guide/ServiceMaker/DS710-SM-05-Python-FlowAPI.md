---
title: DeepStream 7.1 Service Maker Python Flow API
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_service_maker_python_into_to_flow_api.html
author: NVIDIA
published:
created: 2026-11-23
description: Flow API 13 個方法（capture、inject、decode、batch、batch_capture、infer、track、render、encode、retrieve、publish、attach、fork）參數與範例。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ServiceMaker
tags:
  - DeepStream
  - deepstream-7.1
  - pyservicemaker
  - FlowAPI
---

# DeepStream 7.1 Service Maker Python Flow API

## 一、設計理念

- 抽象掉管線細節，著重「**做什麼**」而非「怎麼做」
- 可用 kwargs 覆寫標準 DeepStream 元件屬性，規則：屬性名的 **`-` 改成 `_`**

```python
flow = Flow(Pipeline('capture')).capture([video_file], gpu_id=1)   # gpu-id → gpu_id
```

## 二、方法總覽（DS 7.1）

| 方法 | 類別 | 是否結束 flow |
|------|------|:---:|
| `capture` | 來源 | |
| `inject` | 來源 | |
| `batch_capture` | 來源 + 批次 | |
| `decode` | 處理 | |
| `batch` | 處理 | |
| `infer` | 處理 | |
| `track` | 處理 | |
| `attach` | 處理 | |
| `fork` | 分支 | |
| `render` | 輸出 | ✅ |
| `encode` | 輸出 | ✅ |
| `retrieve` | 輸出 | ✅ |
| `publish` | 輸出 | ✅ |

> DS 7.1 **沒有** `select`、`batch_capture` 的 SourceManager 與音訊 MediaType（DS 8.0 才有）。

## 三、各方法說明

### capture
- 參數：URI 清單，每個 URI 產生一路解碼後串流

```python
Flow(Pipeline("playback")).capture([video_file]).render()()
```

### inject
- 參數：`BufferProvider` 清單，每個 provider 產生一路串流
- provider 需設定 `width`、`height`、`format`（RGB / I420）、`framerate`、`use_gpu`，並覆寫 `generate`

```python
Flow(Pipeline("playback")).inject([p]).render()()
```

### decode
- 無參數；為每路上游加解碼器，主要給 inject 進來的壓縮資料

```python
Flow(Pipeline("test")).inject([JpegBufferProvider(jpeg_file)]).decode().render()()
```

### batch
| 參數 | 說明 | 預設 |
|------|------|------|
| `batch_size` | 批次串流數 | 串流數 |
| `width` / `height` | 批次解析度 | 1920 × 1080 |

```python
Flow(Pipeline("playback")).capture(uri_list).batch().render()()
```

### batch_capture
- 參數：URI 清單或**來源設定檔**（SourceConfig YAML）；擷取並批次化

```python
Flow(Pipeline("playback")).batch_capture(uri_list).render()()
```

### infer
- `config`：模型設定檔；其餘標準 nvinfer 參數可覆寫設定檔

```python
Flow(Pipeline("infer")).batch_capture(uri_list).infer(pgie_config).render()()
```

### track
- **必須接在 `infer` 之後**；接受標準 nvtracker 參數

```python
Flow(Pipeline("tracker")).batch_capture(uri_list).infer(pgie_config).track(
    ll_config_file="/opt/nvidia/deepstream/deepstream/samples/configs/deepstream-app/config_tracker_NvDCF_perf.yml",
    ll_lib_file="/opt/nvidia/deepstream/deepstream/lib/libnvds_nvmultiobjecttracker.so"
).render()()
```

### render（結束 flow）
- `mode`：`RenderMode.DISPLAY`（預設）/ `RenderMode.DISCARD`；可加標準 sink 參數（如 `sync`）

```python
Flow(Pipeline("playback")).capture([video_file]).render(mode=RenderMode.DISCARD)()
```

### encode（結束 flow）
| 參數 | 說明 | 預設 |
|------|------|------|
| 目的 URI | `file://`（省略時預設）或 `rtsp://`（必須含埠） | — |
| `profile` | 0 baseline、1 constrained baseline、2 main、4 high | 0 |
| `iframeinterval` | I 幀間隔 | 10 |
| `bitrate` | 位元率 | 2000000 |

```python
Flow(pipeline).capture([video_file]).encode("output.mp4", sync=True)()
Flow(pipeline).capture([video_file]).encode("rtsp://localhost:8554/ds")()
```

### retrieve（結束 flow）
- 參數：實作 `consume` 的 `BufferRetriever`

```python
Flow(Pipeline("retrieve")).capture([video_file]).retrieve(MyBufferRetriever())()
```

### publish（結束 flow）
| 參數 | 說明 |
|------|------|
| `msg_broker_proto_lib` | 底層 broker 函式庫 |
| `msg_broker_conn_str` | 連線字串 |
| `topic` | topic |
| `msg_conv_config` | msgconv 來源資訊設定檔 |

### attach
| 參數 | 說明 |
|------|------|
| `what` | Probe 物件，或共享函式庫中的 probe 名稱 |
| `name` | 實例名稱（共享函式庫 probe 用） |

```python
from pyservicemaker import Pipeline, Flow

Flow(Pipeline("publish")).batch_capture(uri_list).infer(pgie_config) \
    .attach(what="add_message_meta_probe", name="message_generator") \
    .publish(
        msg_broker_proto_lib="/opt/nvidia/deepstream/deepstream/lib/libnvds_kafka_proto.so",
        msg_broker_conn_str="localhost;9092",
        topic="test4app",
    )()
```

### fork
- 無參數；分出多個分支，各自接輸出

```python
flow = Flow(Pipeline("multi-sink")).batch_capture(uri_list).infer(pgie_config).fork()
flow.encode("/tmp/out1.mp4")
flow.encode("/tmp/out2.mp4")
flow.render(sync=True)
flow()
```

## 相關筆記

- [[DS710-SM-04-Python-QuickStart]]
- [[DS710-SM-08-Python-Migration]] — 傳統設定對應 Flow 方法
- [[DS800-ServiceMaker-Python-FlowAPI]] — DS 8.0 版本（11 方法 + 音訊）
