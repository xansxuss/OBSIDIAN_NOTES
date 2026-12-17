---
title: DeepStream 7.1 Service Maker 應用範例解析 - python/pipeline_api/deepstream_test2_app
source: /opt/nvidia/deepstream/deepstream-7.1/service-maker/sources/apps/python/pipeline_api/deepstream_test2_app/deepstream_test2.py
author: NVIDIA
published:
created: 2026-12-11
description: Service Maker Python Pipeline API範例，PGIE+Tracker+兩層SGIE串接，與C++版Test2拓撲一致，程式化建構與YAML雙模式切換
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/service-maker/apps
tags:
  - DeepStream
  - ServiceMaker
  - deepstream-7.1
  - sample-code
  - PipelineAPI
  - Python
  - Tracker
  - SGIE
---

# python/pipeline_api/deepstream_test2_app 原始碼解析

> 檔案：`deepstream_test2.py`。對應 C++ [[DS710-SM-APP-03-CppTest2]]／Flow API 版 [[DS710-SM-APP-09-PyFlowTest2]] 的 Pipeline API 寫法，`ObjectCounterMarker`/`osd` 疊字邏輯與 [[DS710-SM-APP-13-PyPipelineTest1]] 的「非張量分支」完全相同，本篇重點只在管線拓撲與雙模式切換的程式化寫法。

## 一、三個獨立命名的 `nvinfer`——與 C++ 版本拓撲一致

```python
(Pipeline(PIPELINE_NAME).add("filesrc", "src", {"location": file_path}).add("h264parse", "parser").add("nvv4l2decoder", "decoder")
    .add("nvstreammux", "mux", {"batch-size": 1, "width": 1280, "height": 720})
    .add("nvinfer", "pgie", {"config-file-path": PGIE_CONFIG_FILE_PATH})
    .add("nvinfer", "sgie1", {"config-file-path": SGIE1_CONFIG_FILE_PATH})
    .add("nvinfer", "sgie2", {"config-file-path": SGIE2_CONFIG_FILE_PATH})
    .add("nvtracker", "tracker", {"ll-config-file": TRACKER_LL_CONFIG_FILE, "ll-lib-file": TRACKER_LL_LIB_FILE})
    .link("mux","pgie", "tracker", "sgie1", "sgie2", "osd", "sink")
    .attach("pgie", Probe("counter", ObjectCounterMarker()))
    .attach("pgie", "measure_fps_probe", "my probe"))
```
與 C++ 版 [[DS710-SM-APP-03-CppTest2]] 的元件命名（`infer`/`vehicle_make_classifier`/`vehicle_type_classifier`）略有不同（本篇用 `pgie`/`sgie1`/`sgie2`，更貼近官方 `deepstream-test2` C 範例慣例），但拓撲完全一致：`mux→pgie→tracker→sgie1→sgie2→osd→sink`。probe 掛在 `pgie`（第一層偵測）而非 tracker 之後——與 C++ 版把 probe 掛在 `converter`（SGIE 之後）不同，統計的時間點不同（這裡統計的是 PGIE 剛輸出、尚未經 tracker/SGIE 分類精煉的物件數量）。

## 二、YAML 模式下 probe 掛載點名稱需對應設定檔中的元件名

```python
if file_ext in [".yaml", ".yml"]:
    Pipeline(PIPELINE_NAME, file_path).attach("pgie", Probe("counter", ObjectCounterMarker())).start().wait()
```
`attach("pgie", ...)` 中的 `"pgie"` 必須與 YAML 設定檔內定義的元件名稱一致——這點對所有支援 YAML 模式的範例都成立（也包括 [[DS710-SM-APP-13-PyPipelineTest1]] 用 `"infer"`），顯示 YAML 宣告式建構與程式化 `.attach()` 呼叫之間透過**元件名稱字串**耦合，使用者若自行調整 YAML 設定檔的元件命名，對應的 `.attach()` 呼叫也要同步修改。

## 三、與其他模組/範例的關係

- C++ 對應版本見 [[DS710-SM-APP-03-CppTest2]]；Flow API 對應版本見 [[DS710-SM-APP-09-PyFlowTest2]]。
- `ObjectCounterMarker`/`osd` 疊字邏輯詳細說明見 [[DS710-SM-APP-13-PyPipelineTest1]]。
- `measure_fps_probe` 模組見 [[DS710-SM-MOD-03-MeasureFpsProbe]]。

## 相關筆記

- [[DS710-SM-APP-03-CppTest2]]
- [[DS710-SM-APP-09-PyFlowTest2]]
- [[DS710-SM-APP-13-PyPipelineTest1]]
