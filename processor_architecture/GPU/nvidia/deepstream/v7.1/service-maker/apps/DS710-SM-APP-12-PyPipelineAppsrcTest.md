---
title: DeepStream 7.1 Service Maker 應用範例解析 - python/pipeline_api/deepstream_appsrc_test_app
source: /opt/nvidia/deepstream/deepstream-7.1/service-maker/sources/apps/python/pipeline_api/deepstream_appsrc_test_app/deepstream_appsrc_test.py
author: NVIDIA
published:
created: 2026-12-11
description: Service Maker Python Pipeline API範例，示範dict屬性add()/tuple-pair link()語法，與C++ Feeder/Receiver搭配PyTorch DLPack跨兩條管線交換張量
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/service-maker/apps
tags:
  - DeepStream
  - ServiceMaker
  - deepstream-7.1
  - sample-code
  - PipelineAPI
  - Python
  - PyTorch
---

# python/pipeline_api/deepstream_appsrc_test_app 原始碼解析

> 檔案：`deepstream_appsrc_test.py`。Service Maker **Python Pipeline API**（`pyservicemaker` 套件中與 C++ `Pipeline` 類別同名、API 風格幾乎一致的元件層級建構介面，與同樣來自 `pyservicemaker` 但更高階的 Flow API——見 [[DS710-SM-APP-07-PyFlowAppsrcTest]] 系列——是同一個套件提供的**兩種不同抽象層級**）系列範例第一篇。場景與 Flow API 版的 appsrc_test（[[DS710-SM-APP-07-PyFlowAppsrcTest]]）相同（PyTorch 張量跨管線交換），但改用更貼近 C++ `Pipeline` 的元件逐一建構語法。

## 一、Python `Pipeline` API 語法——`dict` 屬性與 `tuple` pad 配對

```python
p1.add("appsrc", "src", {"caps": f"video/x-raw(memory:NVMM), format=RGB, width={VIDEO_WIDTH}, height={VIDEO_HEIGHT}, framerate=30/1", "do-timestamp": True})
p1.add("nvvideoconvert", "convert", {"nvbuf-memory-type": 2, "compute-hw": 1})
p1.link("src", "convert").link(("convert", "mux"), ("", "sink_%u")).link("mux", "sink")
```
對照 C++ 版 `.add("appsrc", "appsrc", "do-timestamp", true, "caps", appsrcCaps, ...)`（鍵值對以可變參數列表傳遞），Python 版把元件屬性改用**一個 `dict` 字典**一次傳入（`{"caps": ..., "do-timestamp": True}`）——這是 Python 語言慣例自然的對應（Python 的具名參數與字典比 C++ 可變參數模板更直觀）；動態 pad 連接語法也從 C++ 的「兩個陣列」`({...}, {...})` 改為 **tuple 配對** `("convert", "mux"), ("", "sink_%u")`，語意相同（來源元件序列與對應 pad 樣板序列）但換成 Python 的 tuple 寫法。

## 二、`Feeder`/`Receiver`——Python Pipeline API 的掛載包裝類別

```python
p1.attach("src", Feeder("feeder", MyBufferProvider(queue)), tips="need-data/enough-data")
...
p2.attach("sink", Receiver("receiver", MyBufferRetriever(queue)), tips="new-sample")
```
`Feeder(名稱, BufferProvider物件)`/`Receiver(名稱, BufferRetriever物件)` 是 Python Pipeline API 用來包裝「資料生產者/消費者」掛載的類別（對應 C++ `DataFeeder`/`DataReceiver` 的角色），`tips="need-data/enough-data"`（對比 Flow API 版本的 `generate()`/`consume()` 回呼寫法完全相同，只是這裡改用 Pipeline API 的 `.attach(元件, 包裝物件, tips=訊號名稱)` 呼叫慣例）——`MyBufferProvider`/`MyBufferRetriever` 兩個類別本身與 Flow API 版（[[DS710-SM-APP-07-PyFlowAppsrcTest]]）完全相同（繼承 `BufferProvider`/`BufferRetriever`，實作 `generate()`/`consume()`，透過 DLPack 與 PyTorch 互通），顯示**這些資料交換用的使用者類別是兩套 API 共用的**，差異只在如何把它們掛載到管線上。

## 三、`platform.processor() == "aarch64"`——跨平台 sink 選擇的 Python 寫法

```python
p1.add("nv3dsink" if platform.processor() == "aarch64" else "nveglglessink", "sink", {"sync": False})
```
對應 C++ 版的 `#if defined(__aarch64__)` 前置處理器判斷，Python 版因為沒有編譯期前置處理器，改用**執行期**的 `platform.processor()` 檢查架構字串——這是 C++/Python 平台判斷機制本質差異的直接體現：C++ 在編譯期決定目標平台程式碼（條件式編譯，未選中的分支甚至不會被編譯進執行檔），Python 則必須在執行期用條件運算式動態決定，兩者最終效果相同但發生的時機不同。

## 四、兩條獨立管線＋`Queue`——與 Flow API 版本相同的整體架構

本篇與 [[DS710-SM-APP-07-PyFlowAppsrcTest]] 的整體拓撲完全相同：兩條獨立 `Pipeline`（`p1`「appsrc-test」/`p2`「appsink-test」）透過 `Queue(maxsize=10)` 交換 PyTorch 張量，差異只在建構管線的 API 風格（Pipeline API 逐元件 `.add()`/`.link()` vs Flow API 的 `.batch_capture()`/`.inject()`/`.retrieve()`）——兩個版本的存在，讓使用者可以依偏好的抽象層級選擇 Python API 的使用方式，兩者底層共用同一個 `pyservicemaker` 執行引擎。

## 五、與其他模組/範例的關係

- 整體架構與 PyTorch/DLPack 互通機制完整說明見 Flow API 對應版 [[DS710-SM-APP-07-PyFlowAppsrcTest]]。
- C++ Pipeline API 對應版本見 [[DS710-SM-APP-01-CppAppsrcTest]]。

## 相關筆記

- [[DS710-SM-APP-07-PyFlowAppsrcTest]]
- [[DS710-SM-APP-01-CppAppsrcTest]]
