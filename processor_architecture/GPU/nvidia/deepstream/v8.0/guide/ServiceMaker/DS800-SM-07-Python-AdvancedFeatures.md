---
title: "DeepStream 8.0 ServiceMaker Python 進階功能"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_service_maker_python_advanced_features.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: pyservicemaker 進階功能：BufferOperator/Retriever、Metadata、CommonFactory、Pipeline Messages、OSD 與 MediaExtractor
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ServiceMaker
tags:
  - DeepStream
  - ServiceMaker
  - Python
  - pyservicemaker
  - AdvancedFeatures
---

## 處理 Buffer

ServiceMaker 的 `Buffer` 物件代表一個**批次**的資料與對應 metadata，提供 `batch_size` 與 `batch_meta` 兩個屬性。Buffer 通常經由 `BufferOperator` 或 `BufferRetriever` 介面傳入，兩者都由應用程式實作。差別在於 `BufferOperator` 在管線內（可決定是否丟棄 buffer）、`BufferRetriever` 則在管線末端取用資料。

**BufferOperator**：`handle_buffer` 回傳 `False` 時，目前 buffer 會被丟棄。下例每兩張丟一張：

```python
from pyservicemaker import BufferOperator, Probe
class FrameSkipper(BufferOperator):
    def __init__(self):
        super().__init__()
        self._frames = 0
    def handle_buffer(self, buffer):
        self._frames += 1
        return (self._frames % 2) != 0      # 奇數張保留、偶數張丟棄
pipeline.attach("mux", Probe("probe", FrameSkipper()))   # 下游只會收到兩張中的一張
```

**BufferRetriever**：需對 buffer 做重運算時的首選。把 `nveglglessink` 換成 `appsink`，再附加帶有 `BufferRetriever` 實作的 `Receiver`：

```python
from pyservicemaker import BufferRetriever, Receiver
class MyBufferRetriever(BufferRetriever):
    def consume(self, buffer):
        tensor = buffer.extract(0)          # 取出批次中第一個 buffer 的資料
pipeline.attach("sink", Receiver("receiver", MyBufferRetriever(queue)), tips="new-sample")
```

ServiceMaker 的 Tensor 可轉成任何相容 DLPack 的框架 tensor（如 PyTorch）：`torch.utils.dlpack.from_dlpack(tensor.clone())`。

> 若要保留 tensor 資料供日後使用，必須用 `clone()` 複製，因為 `BufferRetriever` 位在管線末端，`consume()` 回傳後 buffer 就會被釋放。

**從 tensor 建立 buffer**：常用於 `BufferProvider` 的實作，搭配 `Feeder` 類別與 `appsrc` 把資料注入管線。載入 PyTorch RGB tensor 的例子：

```python
class MyBufferProvider(BufferProvider):
    def generate(self, size):
        torch_tensor = torch.load('tensor_data.pt')
        ds_tensor = as_tensor(torch_tensor, "HWC")
        return ds_tensor.wrap(ColorFormat.RGB)
# 把 urisrcbin 換成 appsrc 以接上 MyBufferProvider
pipeline.add("appsrc", "src", {"caps": f"video/x-raw(memory:NVMM), format=RGB, width={width}, height={height}, framerate=30/1", "do-timestamp": True})
```

也可以由 Python 位元組串列建立：`Buffer([0]*(320*240*3))` 產生全黑畫面。

## 運用 Metadata

Metadata 提供 buffer 的額外資訊。從 buffer 取得的 `BatchMetadata` 是所有其他 metadata 的根，管理 metadata 池並提供取得 metadata 的方法。

| Metadata | 說明 |
| --- | --- |
| `BatchMetadata` | 一個 buffer 內一批影格的 metadata（批次大小、影格數），並以 `frame_items` 提供 `FrameMetadata` 清單 |
| `FrameMetadata` | 批次內單張影格的 metadata（影格可來自不同輸入串流）：尺寸、時間戳、影格編號等 |
| `ObjectMetadata` | 物件偵測結果，通常由 `nvinfer` 的偵測模型建立，可供 `osd` 繪製 |
| `TensorOutputUserMetadata` | 自訂 user metadata，承載推論模型輸出；`nvinfer` 的 `output-tensor-meta` 設為 True 時附加到影格 metadata |
| `EventMessageUserMetadata` | 把物件偵測資訊轉成訊息物件，供 `nvmsgconv` 發布到各種 IoT 伺服器 |

## Common Factory

ServiceMaker 的 Python 綁定支援直接由 ServiceMaker 外掛建立自訂物件，範例見 `pipeline_api/deepstream_test5_app`：

```python
from pyservicemaker import CommonFactory
# 以 "smart_recording_action" 建立 Smart Recording 控制器，命名為 "sr_controller"
CommonFactory.create("smart_recording_action", "sr_controller")
```

## Pipeline Messages

管線執行時會產生各種訊息。`start` 方法支援 `on_message` 參數，讓開發者檢視並回應；它是可呼叫物件，接收目前管線與收到的訊息兩個參數。有兩種重要訊息的綁定：

| 訊息 | 欄位 | 說明 |
| --- | --- | --- |
| `StateTransitionMessage`（管線狀態轉換） | `old_state`、`new_state`、`origin` | 上一個狀態、目前狀態、觸發訊息的節點名稱 |
| `DynamicSourceMessage`（經 REST API 新增／移除來源；使用 `nvmultiurisrcbin` 時產生） | `source_added`（新增或移除）、`source_id`、`sensor_id`、`sensor_name`、`uri` | 來源索引、唯一感測器字串、有意義的名稱、URI |

## 其他工具

| 功能 | 說明 |
| --- | --- |
| OSD 子模組 `osd` | 進階顯示控制：`Text`（格式化字串）、`Rect`（彩色矩形）、`Line`、`Arrow`、`Circle`、`EventHandler`（回應滑鼠事件的內建類別）；範例見 `flow_api/deepstream_test1_app` |
| `EngineFileMonitor`（`utils`） | 監看模型引擎檔，檔案更新時重新啟動推論，不中斷整條管線（見 test5 範例） |
| `PerfMonitor`（`utils`） | 即時監看影格率；需先套用在管線的某個節點上；與 `nvmultiurisrcbin` 搭配時，新來源需另行註冊 |
| `MediaInfo` | 取得媒體來源資訊：`utils.MediaInfo.discover("sample.mp4")` |
| `MediaExtractor`（`utils`） | 從多個媒體來源擷取影像影格；每個來源以 `MediaChunk`（`source`、`start_pts`、`duration`）定義；`MediaExtractor` 是可呼叫物件；僅適用 x86 系統 |

`MediaExtractor` 範例：8 個 chunk，各取 40 秒起的 1 秒影格，每個 chunk 用一個執行緒與獨立的 `inject → render` 管線處理：

```python
chunks = [MediaChunk(f, start_pts=int(40*1e9), duration=int(1e9)) for f in [VIDEO_FILE]*N_CHUNKS]  # 時間單位為奈秒
with MediaExtractor(chunks=chunks, batch_size=N_CHUNKS) as extractor:
    qs = extractor()                                     # 每個 chunk 一個影格佇列
    with ThreadPoolExecutor(max_workers=N_CHUNKS) as exe:
        render_mode = RenderMode.DISPLAY if ENABLE_DISPLAY else RenderMode.DISCARD
        exe.map(lambda q: Flow(Pipeline("renderer")).inject([MyBufferProvider(q, 1280, 720)]).render(render_mode, sync=False)(), qs)
```

其中 `MyBufferProvider.generate` 從佇列取影格（逾時 5 秒），取到 `None` 或逾時就回傳空 `Buffer()` 結束，否則回傳 `frame.tensor.wrap(ColorFormat.RGB)`。

## Prepare 與 Activate；狀態轉換

`pipeline.prepare()` 與 `activate()`、`wait()` 的用途以及狀態轉換（Start：idle → running；Prepare+Activate：idle → paused → running；Wait：暫停目前執行緒直到管線結束；Stop：回到 idle）與 C++ 版相同，見 [[DS800-SM-02-Cpp]]。範例見 Sample Test 5。
