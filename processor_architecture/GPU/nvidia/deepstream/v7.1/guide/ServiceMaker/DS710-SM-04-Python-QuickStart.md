---
title: DeepStream 7.1 Service Maker Python 快速上手
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_service_maker_python_quick_start.html
author: NVIDIA
published:
created: 2026-11-23
description: pyservicemaker 快速上手：Pipeline 與 Flow 概念、影片播放器、物件偵測、tensor probe、BufferProvider / BufferRetriever 與 PyTorch DLPack 互轉。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ServiceMaker
tags:
  - DeepStream
  - deepstream-7.1
  - pyservicemaker
  - FlowAPI
  - DLPack
---

# DeepStream 7.1 Service Maker Python 快速上手

## 一、Pipeline 與 Flow

- **Pipeline**：由多個處理節點串成，資料沿鏈流動；每個節點負責擷取、解碼、處理或渲染等功能
- 空的 Pipeline 什麼都不做，需要用 **Flow** 定義資料流
- Flow 方法以**前一步的輸出為輸入**，呼叫順序決定行為

```python
from pyservicemaker import Pipeline
pipeline = Pipeline("sample-pipeline")
```

## 二、影片播放器

```python
from pyservicemaker import Pipeline, Flow

pipeline = Pipeline("playback")
video_file = "/opt/nvidia/deepstream/deepstream/samples/streams/sample_1080p_h264.mp4"
Flow(pipeline).capture([video_file]).render()()   # 最後的 () 執行到處理結束
```

等價寫法：

```python
Flow(pipeline).capture([video_file]).render()
pipeline.start()
pipeline.wait()
```

## 三、物件偵測

```python
from pyservicemaker import Pipeline, Flow

pipeline = Pipeline("detector")
infer_config = "/opt/nvidia/deepstream/deepstream/samples/configs/deepstream-app/config_infer_primary.yml"
video_file = "/opt/nvidia/deepstream/deepstream/samples/streams/sample_1080p_h264.mp4"
Flow(pipeline).batch_capture([video_file]).infer(infer_config).render()()
```

- `infer` 使用 ResNet18 偵測模型，結果以 BBox 疊加顯示

## 四、Probe 讀取原始 tensor

```python
from pyservicemaker import Pipeline, Flow, Probe, BatchMetadataOperator
import torch

class TensorOutput(BatchMetadataOperator):
    def handle_metadata(self, batch_meta):
        for frame_meta in batch_meta.frame_items:
            for user_meta in frame_meta.tensor_items:                       # 每幀的 tensor user meta
                for n, tensor in user_meta.as_tensor_output().get_layers().items():
                    print(f"tensor name: {n}")
                    torch_tensor = torch.utils.dlpack.from_dlpack(tensor.clone())  # 轉 PyTorch

pipeline = Pipeline("detector")
probe = Probe('tensor_retriver', TensorOutput())
Flow(pipeline).batch_capture([video_file]) \
    .infer(infer_config, output_tensor_meta=True) \   # 開啟 tensor meta 輸出
    .attach(probe).render()()
```

**邏輯說明**
1. `output_tensor_meta=True`（對應 nvinfer `output-tensor-meta`）讓推論輸出原始 tensor
2. `BatchMetadataOperator.handle_metadata` 在每個批次被呼叫
3. `tensor.clone()` 後再轉 DLPack，避免動到原資料

## 五、BufferProvider（注入自製資料）

```python
from pyservicemaker import BufferProvider, Buffer

class MyBufferProvider(BufferProvider):
    def __init__(self, width, height, device='cpu', framerate=30, format="RGB", expected=300):
        super().__init__()
        self.width, self.height = width, height
        self.format, self.framerate, self.device = format, framerate, device
        self.count, self.expected = 0, expected

    def generate(self, size):
        self.count += 1
        if self.count > self.expected:
            return Buffer()                                   # 空 Buffer → 結束管線
        return Buffer([128] * (self.width * self.height * 3)) # 灰色 RGB 幀

Flow(Pipeline("playback")).inject([MyBufferProvider(640, 480)]).render()()
```

> 官方範例使用未定義的 `self.count` / `self.expected`，上方已補上初始化與遞增。

## 六、BufferRetriever（取出資料）

```python
from pyservicemaker import Pipeline, Flow, BufferRetriever

class MyBufferRetriever(BufferRetriever):
    def consume(self, buffer):
        tensor = buffer.extract(0)   # 非批次資料傳 0；批次資料傳 batch id
        return 1

Flow(Pipeline("retrieve")).capture([video_file]).retrieve(MyBufferRetriever())()
```

## 七、Tensor 互轉（DLPack）

```python
# PyTorch → pyservicemaker（注入用）
from pyservicemaker import BufferProvider, ColorFormat, as_tensor
import torch

class MyBufferProvider(BufferProvider):
    def generate(self, size):
        torch_tensor = torch.load('tensor_data.pt')
        ds_tensor = as_tensor(torch_tensor, "HWC")   # 指定排列
        return ds_tensor.wrap(ColorFormat.RGB)

# pyservicemaker → PyTorch
torch_tensor = torch.utils.dlpack.from_dlpack(tensor.clone())
```

> DS 7.1 版 Quick Start **沒有音訊範例**（DS 8.0 才加入 `MediaType.AUDIO`）。

## 相關筆記

- [[DS710-SM-05-Python-FlowAPI]] — Flow 方法完整說明
- [[DS710-SM-07-Python-AdvancedFeatures]] — Buffer / Metadata 進階
