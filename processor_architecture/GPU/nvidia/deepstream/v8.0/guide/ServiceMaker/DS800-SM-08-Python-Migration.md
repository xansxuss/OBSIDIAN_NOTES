---
title: "DeepStream 8.0 ServiceMaker 傳統應用遷移（Python）"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_service_maker_traditional_app_migration.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: 把傳統 DeepStream 設定檔應用遷移到 Python Flow API 的來源/管線/Sink 對照表
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ServiceMaker
tags:
  - DeepStream
  - ServiceMaker
  - Python
  - FlowAPI
  - Migration
---

把傳統 DeepStream 應用遷移到使用 Pipeline API 的 Python 應用，指引與 C++ ServiceMaker API 一致（見 [[DS800-SM-02-Cpp]]）。因此本頁聚焦在遷移為使用 **Flow API** 的 Python 應用。

## 1. 定義影像來源

ServiceMaker 用 **Source List YAML** 定義輸入（來源資訊與輸入設定；規格見 [[DS800-SM-02-Cpp]] 的 SourceConfig），有了來源清單就能建立批次擷取 flow：

```python
from pyservicemaker import Pipeline, Flow
Flow(Pipeline("my-pipeline")).batch_capture("my_source_list.yaml")
```

## 2. 管線客製化

傳統應用設定檔中預先定義的區段，各自對應到一個 Flow API 函式：

| 傳統 DS 設定區段 | Flow API |
| --- | --- |
| `primary-gie` | `infer` |
| `secondary-gie` | `infer` |
| `tracker` | `track` |

## 3. Sink 管理

每種傳統應用支援的 sink 類型都有對應的 Flow API 函式：

| 傳統 DS Sink 類型 | Flow API |
| --- | --- |
| Fakesink | `render(mode=RenderMode.DISCARD)` |
| Display | `render(mode=RenderMode.DISPLAY)` |
| File | `encode("/tmp/sample.mp4")` |
| UDP | `encode("udp://localhost:5400")` |
| RTSP | `encode("rtsp://localhost:5400")` |
| MsgConvBroker | `publish` |

要啟用多個 sink，用 `fork()` 分叉目前 flow，再各自附加 sink 函式（見 [[DS800-SM-05-Python-FlowAPI]] 的鏈式呼叫說明）。
