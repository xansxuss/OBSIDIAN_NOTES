---
title: DeepStream 7.1 Service Maker 應用範例總覽
source: /opt/nvidia/deepstream/deepstream-7.1/service-maker/sources/apps/
author: NVIDIA
published:
created: 2026-12-11
description: Service Maker 17個應用範例索引，涵蓋C++/Python Flow API/Python Pipeline API三種語言風格的appsrc/test1-5場景對照
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/service-maker/apps
tags:
  - DeepStream
  - ServiceMaker
  - deepstream-7.1
  - index
---

# Service Maker 應用範例總覽（17篇）

`service-maker/sources/apps/` 下的範例依語言與 API 風格分成三組，每組都涵蓋相同的 5 個官方經典場景（appsrc_test、test1~test5），方便橫向比較同一場景在不同抽象層級下的寫法差異。

## 一、總表

| 場景 | C++ Pipeline API | Python Flow API | Python Pipeline API |
|---|---|---|---|
| appsrc_test（appsrc/appsink 雙管線＋PyTorch張量交換） | [[DS710-SM-APP-01-CppAppsrcTest]] | [[DS710-SM-APP-07-PyFlowAppsrcTest]] | [[DS710-SM-APP-12-PyPipelineAppsrcTest]] |
| test1（PGIE＋物件計數疊字，YAML/程式化雙模式） | [[DS710-SM-APP-02-CppTest1]] | [[DS710-SM-APP-08-PyFlowTest1]] | [[DS710-SM-APP-13-PyPipelineTest1]]（含純Python ResNet張量後處理＋NMS） |
| test2（PGIE＋Tracker＋兩層SGIE） | [[DS710-SM-APP-03-CppTest2]] | [[DS710-SM-APP-09-PyFlowTest2]] | [[DS710-SM-APP-14-PyPipelineTest2]] |
| test3（多路來源＋Tiler拼接顯示） | [[DS710-SM-APP-04-CppTest3]] | [[DS710-SM-APP-10-PyFlowTest3]] | [[DS710-SM-APP-15-PyPipelineTest3]] |
| test4（tee分流＋Kafka雲端上報） | [[DS710-SM-APP-05-CppTest4]] | [[DS710-SM-APP-11-PyFlowTest4]] | [[DS710-SM-APP-16-PyPipelineTest4]] |
| test5（旗艦範例：多管線/多來源模式/智慧錄影/效能監控） | [[DS710-SM-APP-06-CppTest5]] | （無對應，僅 cpp／pipeline_api 提供） | [[DS710-SM-APP-17-PyPipelineTest5]] |

共 6（cpp）＋5（python/flow_api）＋6（python/pipeline_api）＝17 篇。

## 二、三種 API 風格的抽象層級比較

- **C++ Pipeline API**（`deepstream::Pipeline`）：元件層級（`.add()`/`.link()`/`.attach()`），最接近 GStreamer 原生概念，型別安全、編譯期檢查。
- **Python Flow API**（`pyservicemaker.Flow`）：語意層級（`.batch_capture()`/`.infer()`/`.track()`/`.publish()`/`.fork()`），用動詞鏈式呼叫封裝常見樣板邏輯（多路來源建構、tee分流、Kafka發佈皆一行完成），程式碼最精簡但隱藏較多實作細節。
- **Python Pipeline API**（`pyservicemaker.Pipeline`）：與 C++ 版本幾乎一一對應的元件層級 API（`dict` 屬性、`tuple` pad 配對取代 C++ 可變參數與陣列），適合需要精細控制每個元件、或需要與 PyTorch／自訂 Python 後處理深度整合（如 test1 的 ResNet NMS 後處理）的場景。

## 三、觀察重點

1. **具名外掛模組的跨語言重用**：`add_message_meta_probe`、`measure_fps_probe`、`smart_recording_action`/`smart_recording_signal` 等 C++ 模組，在三種 API 中都能用同一個字串名稱掛載，無需額外撰寫 Python 繫結——見 [[DS710-SM-MOD-01-AddMessageMetaProbe]] 等模組筆記。
2. **PyTorch/DLPack 張量互通**是 Python API 獨有、C++ 版本沒有對應的能力，appsrc_test（flow_api 與 pipeline_api 兩版）與 test1（pipeline_api 版，ResNet 張量後處理）充分展示。
3. **`reference_holders` 模式**（見 [[DS710-SM-APP-17-PyPipelineTest5]]）是 Python 垃圾回收語言特有的物件生命週期管理注意事項，C++ 版本不需要。
4. **YAML vs 程式化建構雙模式**在 test1~test4 的多個版本中反覆出現，顯示 Service Maker 設計上鼓勵「管線拓撲用 YAML 宣告、動態邏輯用程式碼補充」的混合使用方式。

## 相關筆記

- [[DS710-SM-MOD-01-AddMessageMetaProbe]] 等 13 個 Service Maker 模組，見 `service-maker/modules/_index.md`
- 與經典 `sample_apps` 系列的對照見 `v7.1/samples/_index.md`
