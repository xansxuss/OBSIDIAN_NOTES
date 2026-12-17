---
title: "DeepStream 8.0 ServiceMaker Python Flow API"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_service_maker_python_into_to_flow_api.html
author: NVIDIA
published: 2025-01-01
created: 2026-11-20
description: Python Flow API 高階管線操作介面，以鏈式呼叫方式組合影片擷取、推論、追蹤、輸出等功能
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ServiceMaker
tags:
  - DeepStream
  - ServiceMaker
  - FlowAPI
  - Python
  - pyservicemaker
---

## 概覽

Python Flow API 以高度抽象的鏈式（chain）呼叫方式組合管線，不需要了解 [[GStreamer]] 底層細節，適合快速原型開發。

```python
from pyservicemaker import Pipeline, Flow

# 最簡單的播放範例
video_file = "/opt/nvidia/deepstream/deepstream/samples/streams/sample_1080p_h264.mp4"
Flow(Pipeline("playback")).capture([video_file]).render()()
```

> **注意**：Flow API 為終端操作（`render` / `retrieve` / `publish`）結尾時，呼叫 `()` 才真正啟動管線。

---

## 安裝位置

```
/usr/local/lib/python3.12/dist-packages/pyservicemaker
```

需安裝 DeepStream SDK 或使用 Docker 容器。

---

## Flow API 方法一覽

### capture — 擷取來源

```python
capture(inputs, source_manager=None, **kwargs)
```

| 參數 | 說明 |
|------|------|
| `inputs` | URI 清單（本地檔案、RTSP 串流等） |
| `source_manager` | 執行期動態新增 / 移除來源的管理物件 |
| `**kwargs` | 覆寫 DS Element 屬性，`-` 以 `_` 替代 |

```python
# 指定 GPU 1 擷取
flow = Flow(Pipeline("capture")).capture([video_file], gpu_id=1)
```

---

### batch_capture — 批次擷取

```python
batch_capture(input, smart_record_config=None, **kwargs)
```

- `input`：URI 清單或來源設定檔路徑
- `smart_record_config`：啟用智慧錄影（選用）
- 自動將多路來源批次化

```python
Flow(Pipeline("batch")).batch_capture(uri_list).render()()
```

---

### decode — 解碼

無參數，對上游每個串流加入解碼器。常用於 `inject` 注入原始影格後的解碼步驟。

```python
Flow(Pipeline("test")).inject([JpegBufferProvider(jpeg_file)]).decode().render()()
```

---

### infer — AI 推論

```python
infer(config, with_triton=False, **kwargs)
```

| 參數 | 說明 |
|------|------|
| `config` | nvinfer 設定檔路徑 |
| `with_triton` | `True` 時透過 Triton Inference Server |
| `**kwargs` | 覆寫設定檔中的屬性 |

```python
pgie_config = "/opt/nvidia/deepstream/deepstream/samples/configs/deepstream-app/config_infer_primary.yml"
Flow(Pipeline("infer")).batch_capture(uri_list).infer(pgie_config).render()()
```

---

### track — 物件追蹤

```python
track(ll_config_file, ll_lib_file, **kwargs)
```

需接在 `infer` 之後。

```python
flow.track(
    ll_config_file="config_tracker_NvDCF_perf.yml",
    ll_lib_file="/opt/nvidia/deepstream/deepstream/lib/libnvds_nvmultiobjecttracker.so"
)
```

---

### encode — 輸出編碼

```python
encode(dest, use_sw_codec=False, profile=0, iframeinterval=10, bitrate=2000000)
```

| 參數 | 說明 |
|------|------|
| `dest` | 目標 URI（`file://` 或 `rtsp://`，省略前綴預設 file） |
| `use_sw_codec` | 使用軟體編碼 |
| `profile` | 0=baseline, 1=constrained baseline, 2=main, 4=high |
| `iframeinterval` | I 幀間隔 |
| `bitrate` | 位元率（預設 2 Mbps） |

```python
Flow(pipeline).capture([video_file]).encode("output.mp4", sync=True)()
```

---

### render — 畫面輸出（終端操作）

```python
render(mode=RenderMode.DISPLAY, enable_osd=True, rtsp_mount_point="ds-test", rtsp_port=8554, **kwargs)
```

| `mode` | 說明 |
|--------|------|
| `DISPLAY` | 本地顯示（預設） |
| `DISCARD` | 捨棄（測試用） |
| `STREAM` | RTSP 串流輸出 |

```python
# 顯示於螢幕
Flow(Pipeline("display")).capture([video_file]).render()()

# 捨棄輸出（僅測試推論效能）
Flow(Pipeline("discard")).capture([video_file]).render(mode=RenderMode.DISCARD)()
```

---

### inject — 注入自訂緩衝區

```python
inject(buffer_providers)
```

- 傳入 `BufferProvider` 子類別清單
- 子類別需覆寫 `generate(size)`，設定 `width`、`height`、`format`（RGB / I420）、`framerate`、`use_gpu`

```python
class MyBufferProvider(BufferProvider):
    def __init__(self, w, h):
        super().__init__()
        self.width, self.height = w, h
        self.format = "RGB"
        self.framerate = 30

Flow(Pipeline("playback")).inject([MyBufferProvider(320, 240)]).render()()
```

---

### retrieve — 擷取緩衝區（終端操作）

```python
retrieve(buffer_retriever)
```

- 傳入 `BufferRetriever` 子類別，實作 `consume(buffer)` 方法
- 透過 `buffer.extract(0)` 取得 tensor，`tensor.shape` 為 (H, W, C)

```python
class MyBufferRetriever(BufferRetriever):
    def __init__(self):
        super().__init__()
        self.frames = 0
    def consume(self, buffer):
        tensor = buffer.extract(0)
        self.frames += 1
        return 1

Flow(Pipeline("retrieve")).capture([video_file]).retrieve(MyBufferRetriever())()
```

---

### publish — 發布事件（終端操作）

```python
publish(msg_broker_proto_lib, msg_broker_conn_str, topic, msg_conv_config)
```

| 參數 | 說明 |
|------|------|
| `msg_broker_proto_lib` | 訊息協定函式庫（如 Kafka） |
| `msg_broker_conn_str` | 連線字串（`host;port`） |
| `topic` | 主題名稱 |
| `msg_conv_config` | 訊息轉換器設定 |

```python
flow.publish(
    msg_broker_proto_lib="libnvds_kafka_proto.so",
    msg_broker_conn_str="localhost;9092",
    topic="test4app"
)()
```

---

### attach — 掛載探針

```python
attach(what, name)
```

- `what`：`Probe` 物件，或共享函式庫中的探針名稱
- `name`：實例名稱

```python
flow.attach(what="add_message_meta_probe", name="message_generator")
```

---

## 音訊支援

```python
from pyservicemaker import Flow, MediaType, Pipeline, RenderMode

# 純音訊擷取
audio_file = "/opt/nvidia/deepstream/deepstream/samples/streams/sonyc_mixed_audio.wav"
Flow(Pipeline("audio")).capture([audio_file], media_types=MediaType.AUDIO).render(RenderMode.DISCARD)()

# 音視訊混合，只保留音訊分支
av_file = "/opt/nvidia/deepstream/deepstream/samples/streams/sample_720p.mp4"
Flow(Pipeline("select-audio")).capture([av_file], media_types=MediaType.AUDIO)...
```

---

## 鏈式呼叫典型範例

```python
# 完整 AI 推論 + 追蹤 + Kafka 發布流程
Flow(Pipeline("publish")).batch_capture(source_list_yaml) \
    .infer(pgie_config) \
    .track(ll_config_file=tracker_config, ll_lib_file=tracker_lib) \
    .attach(what="add_message_meta_probe", name="message_generator") \
    .publish(
        msg_broker_proto_lib="libnvds_kafka_proto.so",
        msg_broker_conn_str="localhost;9092",
        topic="test4app",
        msg_conv_config=msg_conv_config
    )()
```
