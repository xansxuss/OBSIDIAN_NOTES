---
title: DeepStream 7.1 傳統 DeepStream 應用遷移至 Service Maker Python
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_service_maker_traditional_app_migration.html
author: NVIDIA
published:
created: 2026-11-23
description: 將 deepstream-app 傳統設定檔遷移到 pyservicemaker：兩種方式、Source List YAML、設定段落與 sink 類型對應 Flow API。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ServiceMaker
tags:
  - DeepStream
  - deepstream-7.1
  - pyservicemaker
  - Migration
---

# DeepStream 7.1 傳統應用遷移至 Service Maker Python

## 一、兩種方式

| 方式 | 說明 |
|------|------|
| Pipeline API + 設定檔 | 規則與 C++ Service Maker 相同（見 [[DS710-SM-02-Cpp]] 第九節） |
| **Flow API** | 本章重點 |

## 二、定義影像來源

以 **Source List YAML**（SourceConfig 規格）定義輸入，再建立批次擷取 flow：

```python
from pyservicemaker import Pipeline, Flow
Flow(Pipeline("my-pipeline")).batch_capture("my_source_list.yaml")
```

## 三、設定段落 → Flow API

| deepstream-app 設定 | Flow API |
|--------------------|----------|
| `[primary-gie]` | `infer` |
| `[secondary-gie*]` | `infer` |
| `[tracker]` | `track` |

## 四、Sink 類型 → Flow API

| DS sink type | Flow API |
|--------------|----------|
| Fakesink | `render(mode=RenderMode.DISCARD)` |
| Display | `render(mode=RenderMode.DISPLAY)` |
| File | `encode("/tmp/sample.mp4")` |
| UDP | `encode("udp://localhost:5400")` |
| RTSP | `encode("rtsp://localhost:5400")` |
| MsgConvBroker | `publish` |

多個 sink：在目前 flow 呼叫 `fork()`，再分別接各 sink。

## 五、完整對照範例

```python
from pyservicemaker import Pipeline, Flow, RenderMode

flow = (Flow(Pipeline("migrated-app"))
        .batch_capture("sources.yaml")                         # [sourceX] + [streammux]
        .infer("config_infer_primary.yml")                     # [primary-gie]
        .track(ll_config_file="config_tracker_NvDCF_perf.yml", # [tracker]
               ll_lib_file="/opt/nvidia/deepstream/deepstream/lib/libnvds_nvmultiobjecttracker.so")
        .infer("config_infer_secondary_vehicletypes.yml")      # [secondary-gie0]
        .fork())
flow.render(mode=RenderMode.DISPLAY)                           # [sink0] type=2
flow.encode("/tmp/out.mp4")                                    # [sink1] type=3
flow()
```

## 相關筆記

- [[DS710-SM-05-Python-FlowAPI]]
- [[DS710-GS-Ch4-Quickstart]] — 傳統 deepstream-app 設定檔
