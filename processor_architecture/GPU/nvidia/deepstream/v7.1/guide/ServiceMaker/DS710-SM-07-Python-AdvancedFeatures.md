---
title: DeepStream 7.1 Service Maker Python 進階功能
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_service_maker_python_advanced_features.html
author: NVIDIA
published:
created: 2026-11-23
description: pyservicemaker 進階功能：BufferOperator / Retriever / Provider、metadata 類別、CommonFactory、on_message、OSD、EngineFileMonitor、PerfMonitor、MediaExtractor 與 prepare/activate。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ServiceMaker
tags:
  - DeepStream
  - deepstream-7.1
  - pyservicemaker
  - Probe
  - DLPack
---

# DeepStream 7.1 Service Maker Python 進階功能

## 一、Buffer 處理

`Buffer` = 一批資料 + metadata，屬性 `batch_size`、`batch_meta`。

| 類別 | 掛載方式 | 位置 / 特性 |
|------|----------|------------|
| `BufferOperator` | `Probe` | 管線**關鍵路徑**上，可原地修改；回傳 `False` 丟棄 buffer；避免重運算 |
| `BufferRetriever` | `Receiver`（appsink） | 管線尾端，適合較重處理；`consume` 回傳後 buffer 即釋放 → 需 `clone()` 保留 |
| `BufferProvider` | `Feeder`（appsrc） | 注入資料；Buffer 可由 tensor 或 Python list 建立 |

### 跳幀（BufferOperator）

```python
from pyservicemaker import BufferOperator, Probe

class FrameSkipper(BufferOperator):
    def __init__(self):
        super().__init__()
        self._frames = 0

    def handle_buffer(self, buffer):
        self._frames += 1
        return (self._frames % 2) != 0      # 偶數幀回傳 False → 丟棄

pipeline.attach("mux", Probe("probe", FrameSkipper()))
```

### Retriever + PyTorch

```python
from pyservicemaker import BufferRetriever, Receiver
import torch

class MyBufferRetriever(BufferRetriever):
    def consume(self, buffer):
        tensor = buffer.extract(0)
        torch_tensor = torch.utils.dlpack.from_dlpack(tensor.clone())  # clone 後才能在 consume 外使用

pipeline.attach("sink", Receiver("receiver", MyBufferRetriever()), tips="new-sample")
```

### Provider（PyTorch tensor → appsrc）

```python
from pyservicemaker import BufferProvider, ColorFormat, as_tensor
import torch

class MyBufferProvider(BufferProvider):
    def generate(self, size):
        ds_tensor = as_tensor(torch.load('tensor_data.pt'), "HWC")
        return ds_tensor.wrap(ColorFormat.RGB)

pipeline.add("appsrc", "src", {
    "caps": f"video/x-raw(memory:NVMM), format=RGB, width={width}, height={height}, framerate=30/1",
    "do-timestamp": True})
```

## 二、Metadata 類別

| 類別 | 說明 |
|------|------|
| `BatchMetadata` | 根物件；管理 meta pool、批次大小、幀數；`frame_items` 取幀 |
| `FrameMetadata` | 尺寸、時間戳記、幀號；含 Object / Display / user meta |
| `ObjectMetadata` | 偵測結果（通常由 nvinfer 產生、OSD 繪製） |
| `TensorOutputUserMetadata` | 模型原始輸出（nvinfer `output-tensor-meta=True`） |
| `EventMessageUserMetadata` | 偵測轉事件訊息，交給 nvmsgconv 送 IoT 伺服器 |

## 三、CommonFactory

```python
from pyservicemaker import CommonFactory
# 從 smart_recording_action 插件建立智慧錄影控制器
CommonFactory.create("smart_recording_action", "sr_controller")
```

範例：`deepstream_test5_app`。

## 四、Pipeline 訊息（on_message）

```python
def on_message(pipeline, message):
    if isinstance(message, StateTransitionMessage):
        print(message.origin, message.old_state, "->", message.new_state)
    elif isinstance(message, DynamicSourceMessage):
        print("added" if message.source_added else "removed",
              message.source_id, message.sensor_id, message.sensor_name, message.uri)

pipeline.start(on_message=on_message).wait()
```

| 訊息 | 欄位 |
|------|------|
| `StateTransitionMessage` | `old_state`、`new_state`、`origin` |
| `DynamicSourceMessage` | `source_added`、`source_id`、`sensor_id`、`sensor_name`、`uri`（REST API 增減來源時產生，需 nvmultiurisrcbin） |

## 五、工具類別

| 工具 | 說明 |
|------|------|
| OSD gadgets | `Text`、`Rect`、`Line`、`Arrow`、`Circle`、`EventHandler`（滑鼠事件）；見 test1 |
| `utils.EngineFileMonitor` | engine 檔變更時重啟推論，不中斷管線 |
| `utils.PerfMonitor` | 即時 FPS；搭配 nvmultiurisrcbin 時呼叫 `add_stream` / `remove_stream` |
| `utils.MediaInfo` | `MediaInfo.discover("sample.mp4")` 取得媒體資訊 |
| `utils.MediaExtractor` | 由多個 `MediaChunk(source, start_pts, duration)` 抽幀，回傳 queue（幀含 `tensor`、`timestamp`）；**僅 x86** |

### MediaExtractor 範例（多段並行渲染）

```python
from pyservicemaker import BufferProvider, Buffer, Flow, Pipeline, ColorFormat
from pyservicemaker.utils import MediaExtractor, MediaChunk
from concurrent.futures import ThreadPoolExecutor
import queue

VIDEO_FILE = "/opt/nvidia/deepstream/deepstream/samples/streams/sample_720p.mp4"
N_CHUNKS = 8

class MyBufferProvider(BufferProvider):
    def __init__(self, q, width, height):
        super().__init__()
        self._queue = q
        self.format, self.width, self.height = "RGB", width, height
        self.framerate, self.device = 30, 'gpu'

    def generate(self, size):
        try:
            frame = self._queue.get(timeout=2)
            return frame.tensor.wrap(ColorFormat.RGB)
        except queue.Empty:
            return Buffer()                  # 無資料 → 結束

chunks = [MediaChunk(f) for f in [VIDEO_FILE] * N_CHUNKS]
qs = MediaExtractor(chunks=chunks, batch_size=N_CHUNKS)()
with ThreadPoolExecutor(max_workers=N_CHUNKS) as exe:
    exe.map(lambda q: Flow(Pipeline("renderer")).inject([MyBufferProvider(q, 1280, 720)]).render(sync=False)(), qs)
```

## 六、Prepare / Activate（多管線同步啟動）

| 方法 | 作用 |
|------|------|
| `prepare()` | 同執行緒切到 **paused**（可依序暫停多條管線） |
| `activate()` | 新執行緒切到 **playing**（多條同時啟動） |
| `wait()` | 等待 `activate()` 建立的執行緒結束 |
| `stop()` | 回到 idle |

```
start():            idle ─────────────► running
prepare/activate:   idle ─► paused ───► running
```

```python
p1.prepare(); p2.prepare()
p1.activate(); p2.activate()
p1.wait(); p2.wait()
```

## 相關筆記

- [[DS710-SM-06-Python-PipelineAPI]]
- [[DS710-SM-09-Plugin]] — 可用的插件名稱
