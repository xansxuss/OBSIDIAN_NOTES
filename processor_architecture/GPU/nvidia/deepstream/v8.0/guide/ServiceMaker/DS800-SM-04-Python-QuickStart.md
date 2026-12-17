---
title: "DeepStream 8.0 ServiceMaker Python 快速入門"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_service_maker_python_quick_start.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: pyservicemaker 快速入門：Pipeline/Flow 基本概念、物件偵測範例、BufferProvider/Retriever 與 Tensor
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ServiceMaker
tags:
  - DeepStream
  - ServiceMaker
  - Python
  - pyservicemaker
  - QuickStart
---

使用 `pyservicemaker` 的第一個概念是**管線（pipeline）**：由多個處理節點連結而成，處理或操作資料流；每個節點實例執行特定功能（擷取、解碼、處理、推論等）。

```python
from pyservicemaker import Pipeline
pipeline = Pipeline("sample-pipeline")   # 建立空管線（此時什麼都不會做）
```

要讓管線有功能，需為管線建立 **Flow**（資料流），之後可依目標以流暢方式追加各種操作。

## 簡單的影片播放器

```python
from pyservicemaker import Pipeline, Flow
pipeline = Pipeline("playback")
video_file = "/opt/nvidia/deepstream/deepstream/samples/streams/sample_1080p_h264.mp4"
Flow(pipeline).capture([video_file]).render()()   # 最後的 () 觸發執行，直到處理結束
```

Flow 建立後是 callable，用 `()` 呼叫會讓管線持續執行到結束；也可改成：

```python
Flow(pipeline).capture([video_file]).render()
pipeline.start()
pipeline.wait()
```

## 物件偵測應用程式

在播放器基礎上，用 `infer` 方法加入推論：

```python
from pyservicemaker import Pipeline, Flow
pipeline = Pipeline("detector")
infer_config = "/opt/nvidia/deepstream/deepstream/samples/configs/deepstream-app/config_infer_primary.yml"
video_file = "/opt/nvidia/deepstream/deepstream/samples/streams/sample_1080p_h264.mp4"
Flow(pipeline).batch_capture([video_file]).infer(infer_config).render()()
```

此應用對擷取的影片執行以 ResNet18 為基礎的物件偵測；偵測到的物件會自動轉成邊界框疊加在畫面上。

## 客製化：取得推論結果（tensor）

要直接分析推論結果，可把 probe 附加到推論結果上（與 [[DS800-SM-05-Python-FlowAPI]] 的 Buffer 處理有關）：

```python
from pyservicemaker import Pipeline, Flow, Probe, BatchMetadataOperator
import torch

class TensorOutput(BatchMetadataOperator):
    def handle_metadata(self, batch_meta):
        for frame_meta in batch_meta.frame_items:          # 逐影格
            for user_meta in frame_meta.tensor_items:      # 逐 tensor user meta
                for n, tensor in user_meta.as_tensor_output().get_layers().items():
                    print(f"tensor name: {n}")
                    # 轉成 PyTorch tensor（clone 後再用 DLPack，原資料不會被改動）
                    torch_tensor = torch.utils.dlpack.from_dlpack(tensor.clone())

pipeline = Pipeline("detector")
probe = Probe('tensor_retriver', TensorOutput())
Flow(pipeline).batch_capture([video_file]).infer(infer_config, output_tensor_meta=True).attach(probe).render()()
```

`output_tensor_meta=True` 讓推論輸出 tensor 附在 user metadata，再由自訂的 `BatchMetadataOperator` 取出處理。

## 認識 Buffer 與 Tensor

`Buffer` 是在管線節點之間流動的一塊資料（例如一段影像或音訊）。

### BufferProvider（產生 buffer）

實作 `BufferProvider` 介面來產生 buffer。下列範例用 bytes 產生灰色畫面：

```python
from pyservicemaker import BufferProvider, Buffer
class MyBufferProvider(BufferProvider):
    def __init__(self, width, height, device='cpu', framerate=30, format="RGB"):
        super().__init__()
        self.width, self.height = width, height
        self.format, self.framerate, self.device = format, framerate, device
    def generate(self, size):
        data = [128]*(self.width*self.height*3)           # 全部填 128 = 灰色
        return Buffer() if self.count == self.expected else Buffer(data)   # 空 buffer 代表結束
```

建議提供額外資訊（格式、寬、高等）讓管線理解 buffer 內容。不帶參數建立空 buffer 並注入管線，會結束管線。用 `inject` flow 注入：

```python
Flow(Pipeline("playback")).inject([MyBufferProvider(640, 480)]).render()()
```

### BufferRetriever（消費 buffer）

實作 `BufferRetriever` 並搭配 `retrieve` flow 使用。要使用 buffer 資料必須先 `extract` 成 tensor；資料有批次時可能取出多個 tensor，需要用 batch ID；沒有批次時一律傳 0。

```python
from pyservicemaker import Pipeline, Flow, BufferRetriever
class MyBufferRetriever(BufferRetriever):
    def consume(self, buffer):
        tensor = buffer.extract(0)     # 非批次資料：傳 0
        return 1
Flow(Pipeline("retrieve")).capture([video_file]).retrieve(MyBufferRetriever())()
```

### Tensor

Tensor 是深度學習常用的多維陣列。`pyservicemaker` 的 Tensor 方便在 GPU 上處理資料，並透過 DLPack 與其他框架互通。常見做法：先 `clone()` 再傳給 PyTorch tensor，確保原資料不變：`torch.utils.dlpack.from_dlpack(tensor.clone())`。反過來，也可由 PyTorch tensor 建立 pyservicemaker Tensor，再包成 buffer：

```python
from pyservicemaker import BufferProvider, ColorFormat, as_tensor
import torch
class MyBufferProvider(BufferProvider):
    def generate(self, size):
        torch_tensor = torch.load('tensor_data.pt')
        ds_tensor = as_tensor(torch_tensor, "HWC")      # 指定維度排列為 高×寬×通道
        return ds_tensor.wrap(ColorFormat.RGB)
```
