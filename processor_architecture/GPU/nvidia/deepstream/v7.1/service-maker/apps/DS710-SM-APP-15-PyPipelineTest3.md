---
title: DeepStream 7.1 Service Maker 應用範例解析 - python/pipeline_api/deepstream_test3_app
source: /opt/nvidia/deepstream/deepstream-7.1/service-maker/sources/apps/python/pipeline_api/deepstream_test3_app/deepstream_test3.py
author: NVIDIA
published:
created: 2026-12-11
description: Service Maker Python Pipeline API多路來源範例，手動迴圈建立nvurisrcbin並接to nvstreammux動態pad，nvmultistreamtiler多路拼接顯示
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/service-maker/apps
tags:
  - DeepStream
  - ServiceMaker
  - deepstream-7.1
  - sample-code
  - PipelineAPI
  - Python
  - MultiStream
---

# python/pipeline_api/deepstream_test3_app 原始碼解析

> 檔案：`deepstream_test3.py`。對應 C++ [[DS710-SM-APP-04-CppTest3]] 的 Pipeline API 寫法，與 Flow API 版 [[DS710-SM-APP-10-PyFlowTest3]] 形成有趣對比：Flow API 版只需呼叫 `batch_capture(清單)` 一行完成多路來源建構，本篇則與 C++ 版本一樣，需要**手動迴圈**建立每一路來源並逐一連接動態 pad。

## 一、手動迴圈建立多路來源——與 Flow API 版本的對比

```python
file_list = file_path if isinstance(file_path, list) else [file_path]
pipeline = Pipeline(PIPELINE_NAME)
pipeline.add("nvstreammux", "mux", {"batch-size": len(file_list), "width": 1280, "height": 720})
for i, file in enumerate(file_list):
    pipeline.add("nvurisrcbin", f"src_{i}", {"uri": file})
    pipeline.link((f"src_{i}", "mux"), ("", "sink_%u"))
pipeline.add("nvinfer", "infer", {"config-file-path": CONFIG_FILE_PATH})
pipeline.add("nvmultistreamtiler", "tiler", {"width": 1280, "height": 720})
pipeline.link("mux", "infer", "tiler", "osd", "sink")
```
這段迴圈與 C++ 版 [[DS710-SM-APP-04-CppTest3]] 幾乎逐行對應：依清單長度動態建立相同數量的 `nvurisrcbin`（命名為 `src_0`/`src_1`/...），每建立一個就立刻用 `.link((來源, "mux"), ("", "sink_%u"))` 接到 `nvstreammux` 的下一個動態請求 pad（`%u` 讓 GStreamer 自動分配 pad 編號）——**這正是 Flow API 版 `batch_capture(file_list)` 單一呼叫在底層實際做的事情**：Pipeline API 版本把這段樣板邏輯完整攤開在使用者程式碼中，Flow API 版本則把它封裝起來，兩者產生的管線拓撲理論上等價，差異純粹在於**使用者需不需要自己寫這段迴圈**。

## 二、`isinstance(file_path, list)`——Python 動態型別的分支判斷

```python
def main(file_path):
    if isinstance(file_path, list) or not os.path.splitext(file_path)[1] in [".yaml", ".yml"]:
        file_list = file_path if isinstance(file_path, list) else [file_path]
        ...
    else:
        Pipeline(PIPELINE_NAME, file_path).attach("infer", Probe("counter", ObjectCounterMarker())).start().wait()
```
`main()` 的參數 `file_path` 在呼叫端（`sys.argv[1] if len(sys.argv) == 2 else sys.argv[1:]`）依命令列參數數量可能是單一字串（YAML 設定檔路徑）或字串清單（多個 URI）——`main()` 內部用 `isinstance(file_path, list)` 判斷實際型別以決定走哪條分支，這是 Python **動態型別**（同一個參數位置可以接受不同型別，執行期用 `isinstance` 檢查）的典型寫法，與 C++ 強型別語言必須在編譯期就決定參數型別（因此 C++ 版本的多路來源與 YAML 模式通常得用不同的命令列參數格式或重載函式表達）形成對比。

## 三、`nvmultistreamtiler`——多路拼接顯示元件

```python
pipeline.add("nvmultistreamtiler", "tiler", {"width": 1280, "height": 720})
pipeline.link("mux", "infer", "tiler", "osd", "sink")
```
與 C++ 版 [[DS710-SM-APP-04-CppTest3]] 相同，`nvmultistreamtiler` 把批次中的多路畫面依網格排列拼接成單一輸出畫面——這個元件在本篇（Pipeline API）是**顯式**加入管線的，對照 [[DS710-SM-APP-10-PyFlowTest3]]（Flow API 版）完全沒有出現 `nvmultistreamtiler` 字樣（只呼叫 `render()`），印證了 [[DS710-SM-APP-10-PyFlowTest3]] 筆記中的推測：Flow API 的 `render()` 內部很可能依批次大小自動判斷是否需要插入 tiler，而 Pipeline API 則一如既往要求使用者自己顯式加入每一個元件。

## 四、與其他模組/範例的關係

- C++ 對應版本見 [[DS710-SM-APP-04-CppTest3]]；Flow API 對應版本（單行 `batch_capture()`）見 [[DS710-SM-APP-10-PyFlowTest3]]。
- `ObjectCounterMarker`/`osd` 疊字邏輯見 [[DS710-SM-APP-13-PyPipelineTest1]]。

## 相關筆記

- [[DS710-SM-APP-04-CppTest3]]
- [[DS710-SM-APP-10-PyFlowTest3]]
- [[DS710-SM-APP-13-PyPipelineTest1]]
