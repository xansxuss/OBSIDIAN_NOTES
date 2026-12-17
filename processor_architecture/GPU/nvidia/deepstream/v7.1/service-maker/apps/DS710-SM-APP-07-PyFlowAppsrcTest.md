---
title: DeepStream 7.1 Service Maker 應用範例解析 - python/flow_api/deepstream_appsrc_test_app
source: /opt/nvidia/deepstream/deepstream-7.1/service-maker/sources/apps/python/flow_api/deepstream_appsrc_test_app/deepstream_appsrc_test.py
author: NVIDIA
published:
created: 2026-12-11
description: Service Maker Python Flow API範例，示範BufferRetriever/BufferProvider搭配PyTorch DLPack張量交換，兩條獨立Pipeline用Queue跨執行緒串接appsink到appsrc
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/service-maker/apps
tags:
  - DeepStream
  - ServiceMaker
  - deepstream-7.1
  - sample-code
  - FlowAPI
  - Python
  - PyTorch
  - DLPack
---

# python/flow_api/deepstream_appsrc_test_app 原始碼解析

> 檔案：`deepstream_appsrc_test.py`。本篇是 Service Maker **Python Flow API**（`pyservicemaker` 套件提供的高階宣告式管線建構介面，`Flow(pipeline).方法1().方法2()...` 鏈式呼叫）系列範例的第一篇，與 C++ `Pipeline` API（[[DS710-SM-APP-01-CppAppsrcTest]]）的元件逐一 `.add()`/`.link()` 風格不同，Flow API 用**語意化動詞**（`batch_capture`/`infer`/`track`/`render`）描述管線，更接近「做什麼」而非「怎麼接線」。本篇示範的場景也最特別：用 PyTorch 張量作為兩條獨立管線之間的資料交換媒介。

## 一、`BufferRetriever`/`BufferProvider`——Python 層的資料消費/生產介面

```python
class MyBufferRetriever(BufferRetriever):
    def consume(self, buffer):
        tensor = buffer.extract(0).clone()
        self.queue_.put(tensor)
        return 1

class MyBufferProvider(BufferProvider):
    def generate(self, size):
        tensor = self.queue_.get(timeout=2)
        torch_tensor = torch.utils.dlpack.from_dlpack(tensor)
        ds_tensor = as_tensor(torch_tensor, "HWC")
        return ds_tensor.wrap(ColorFormat.RGB)
```
這兩個類別是 C++ `DataReceiver::IDataConsumer`（見 [[DS710-SM-MOD-09-SampleVideoReceiver]]）與 `DataFeeder::IDataProvider`（見 [[DS710-SM-MOD-07-SampleVideoFeeder]]）的 **Python 對應版本**：`consume()`/`generate()` 分別是消費與生產一筆 buffer 的回呼方法，簽名與語意與 C++ 版本一致，但本範例额外示範了 Service Maker 與 **PyTorch 張量系統的互通**：
- `buffer.extract(0)` 從 Service Maker 的 `Buffer` 物件取出底層張量資料的 Python 表示。
- `torch.utils.dlpack.from_dlpack(tensor)` 透過 **DLPack**（一種跨框架的張量記憶體交換標準，讓 PyTorch/TensorFlow/CuPy 等框架可以「零拷貝」共享同一塊 GPU 記憶體所描述的張量，不需要在框架之間複製資料）把 Service Maker 的張量包成 PyTorch 張量。
- `as_tensor(torch_tensor, "HWC")` 反向操作：把一個 PyTorch 張量（依 `"HWC"`——Height-Width-Channel——通道排列慣例宣告）包回 Service Maker 認得的張量格式，`wrap(ColorFormat.RGB)` 再標記色彩格式。

這組雙向轉換讓使用者可以在 `consume()`/`generate()` 回呼中**直接用 PyTorch 操作畫面資料**（例如套用一個 PyTorch 模型做後處理），而不需要離開 GPU 記憶體把資料搬到 CPU 再轉換格式。

## 二、兩條獨立 `Pipeline` 透過 `Queue` 跨執行緒串接

```python
def run_appsink_flow(uri_list, queue):
    appsink_pipeline = Pipeline("appsink")
    appsink_flow = Flow(appsink_pipeline).batch_capture(uri_list).retrieve(MyBufferRetriever(queue))
    appsink_flow()

def run_appsrc_flow(queue):
    appsrc_pipeline = Pipeline("appsrc")
    appsrc_flow = Flow(appsrc_pipeline).inject([MyBufferProvider(queue)]).render()
    appsrc_flow()

def deepstream_appsrc_test_app(uri_list):
    queue = Queue(maxsize=10)
    thread1 = threading.Thread(target=run_appsink_flow, args=(uri_list, queue))
    thread2 = threading.Thread(target=run_appsrc_flow, args=(queue,))
    thread1.start(); thread2.start()
    thread2.join(); thread1.join()
```
本範例不是單一管線，而是**兩條完全獨立的 `Pipeline`**，各自在自己的執行緒中運行：
- **`appsink` 管線**：`batch_capture(uri_list)`（捕捉命令列指定的來源）→ `retrieve(MyBufferRetriever(queue))`（每收到一個 buffer，透過 `consume()` 把張量塞進 `queue`）。
- **`appsrc` 管線**：`inject([MyBufferProvider(queue)])`（用 `generate()` 從 `queue` 取出張量餵入管線）→ `render()`（顯示畫面）。

`Queue(maxsize=10)` 是 Python 標準庫的執行緒安全佇列，充當兩條管線之間的資料交換緩衝區（上限 10 筆，避免生產者太快耗盡記憶體）——這種「用 Python 執行緒＋佇列串接兩條獨立 Service Maker 管線」的架構，讓使用者可以在兩者之間插入任意 Python 邏輯（本例是直接轉手，但也可以在中間插入 PyTorch 模型推論、影像處理等），是 C++ `Pipeline` API 範例中沒有出現過的模式——因為 Python 搭配 PyTorch 生態系做張量層級後處理本就是 Python API 的主要使用情境之一。

## 三、`Flow` API 方法鏈式語意一覽（本篇出現的部分）

- **`batch_capture(uri_list)`**：建立來源並批次捕捉多個 URI（對應 C++ 版本手動迴圈 `.add("nvurisrcbin", ...)`，Flow API 一個方法呼叫完成）。
- **`retrieve(消費者物件)`**：掛接一個 `BufferRetriever` 到管線末端（對應 C++ `.attach("appsink", "sample_video_receiver", ...)`）。
- **`inject([生產者物件])`**：用一或多個 `BufferProvider` 餵入管線（對應 C++ `.attach("appsrc", "sample_video_feeder", ...)`）。
- **`render()`**：加上顯示 sink 並完成管線建構。
- 呼叫鏈結尾的 `()`（如 `appsink_flow()`）才是真正**啟動**管線（`start()+wait()` 的簡寫），前面的鏈式呼叫只是逐步建構描述，最後呼叫才會真正執行。

## 四、與其他模組/範例的關係

- `BufferRetriever`/`BufferProvider` 概念對應 C++ 的 `DataReceiver`/`DataFeeder`，見 [[DS710-SM-MOD-09-SampleVideoReceiver]]／[[DS710-SM-MOD-07-SampleVideoFeeder]]。
- C++ Pipeline API 對應範例見 [[DS710-SM-APP-01-CppAppsrcTest]]。
- Flow API 更完整的 `infer`/`track`/`attach` 鏈式用法見 [[DS710-SM-APP-08-PyFlowTest1]]。

## 相關筆記

- [[DS710-SM-MOD-07-SampleVideoFeeder]]
- [[DS710-SM-MOD-09-SampleVideoReceiver]]
- [[DS710-SM-APP-01-CppAppsrcTest]]
- [[DS710-SM-APP-08-PyFlowTest1]]
