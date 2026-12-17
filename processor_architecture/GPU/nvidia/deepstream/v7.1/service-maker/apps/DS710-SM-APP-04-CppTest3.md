---
title: DeepStream 7.1 Service Maker 應用範例解析 - cpp/deepstream_test3_app
source: /opt/nvidia/deepstream/deepstream-7.1/service-maker/sources/apps/cpp/deepstream_test3_app/deepstream_test3.cpp
author: NVIDIA
published:
created: 2026-12-11
description: Service Maker C++ Pipeline API範例，示範多路nvurisrcbin來源依迴圈動態命名add+connect到nvstreammux，並用nvmultistreamtiler拼接顯示
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/service-maker/apps
tags:
  - DeepStream
  - ServiceMaker
  - deepstream-7.1
  - sample-code
  - PipelineAPI
  - MultiStream
  - Tiler
---

# cpp/deepstream_test3_app 原始碼解析

> 檔案：`deepstream_test3.cpp`。對應傳統 Test3（多路串流輸入＋Tiler 拼接顯示）範例，重點在示範 Service Maker `Pipeline` API 如何**用迴圈動態建立數量不固定的來源元件**並逐一連接到 `nvstreammux` 的請求 pad——這是多路串流應用程式最核心的建構模式。

## 一、命令列多個 URI → 迴圈建立 `nvurisrcbin` 來源

```cpp
uint i, num_sources = argc - 1;
...
for (i = 0; i<num_sources; i++) {
  std::string name = "src_";
  name += std::to_string(i);
  pipeline.add("nvurisrcbin", name, "uri", argv[i + 1]);
}
```
每個命令列參數（`argv[1]`、`argv[2]`、……）都是一路獨立的來源 URI，迴圈依序以 `"src_0"`、`"src_1"`、……動態命名建立對應數量的 `nvurisrcbin`（整合了 URI 解析、解封裝、解碼於一身的高階來源元件，相對 Test1/Test2 手動串接 `filesrc`+`h264parse`+`nvv4l2decoder` 更精簡）——`num_sources` 直接決定了迴圈次數與後續 `nvstreammux`/`nvinfer` 的 `batch-size`，是「來源數量由執行期命令列參數決定」而非寫死在程式碼中的彈性設計。

## 二、第二個迴圈：逐一連接到 `nvstreammux` 的動態 pad

```cpp
pipeline.add("nvstreammux", "mux", "batch-size", num_sources, ...)
    .add("nvinfer", "infer", ..., "batch-size", num_sources)
    .add("nvmultistreamtiler", "tiler", "width", TILER_WIDTH, "height", TILER_HEIGHT)
    ...
    .link("mux", "infer", "tiler", "converter", "osd", "sink");

for (i=0;i<num_sources;i++) {
  std::string src="src_" + std::to_string(i);
  pipeline.link({src, "mux"}, {"", "sink_%u"});
}
```
主幹連接（`mux`→`infer`→`tiler`→`converter`→`osd`→`sink`）用一般的 `.link()` 一次完成，但「每一路來源連到 `mux` 的哪一個動態 pad」需要**各自獨立呼叫** `.link({src, "mux"}, {"", "sink_%u"})`（與 [[DS710-SM-APP-01-CppAppsrcTest]] 介紹過的「兩個陣列」連接語法相同，`sink_%u` 樣板由框架依序實例化成 `sink_0`/`sink_1`/……）——因為每一路來源是獨立的元件實例（不同名稱），無法像主幹一樣用單一 `.link()` 呼叫串起可變數量的來源，故拆成單獨迴圈逐一呼叫。

## 三、`nvmultistreamtiler`——多路畫面拼接顯示

```cpp
.add("nvmultistreamtiler", "tiler", "width", TILER_WIDTH, "height", TILER_HEIGHT)
```
`nvmultistreamtiler` 把批次中多路來源的畫面依網格拼接成單一輸出畫面（例如 4 路來源自動排成 2×2），`width`/`height` 是拼接後輸出畫面的整體解析度（`TILER_WIDTH`/`TILER_HEIGHT` 常數，1280×720，小於個別來源的原始解析度，因為多路畫面縮小後拼接才看得下）——這是多路顯示應用程式的標準元件，在傳統與 Service Maker 範例中用法一致。

## 四、`ObjectCounter` probe 依建構路徑掛在不同階段

與 [[DS710-SM-APP-02-CppTest1]]/[[DS710-SM-APP-03-CppTest2]] 相同的行內 `ObjectCounter` 類別定義，YAML 路徑掛在 `infer`，程式化路徑同樣掛在 `infer`（而非 Test2 選擇的 `converter`）——因為 Test3 的管線中 `tiler` 會把多路畫面合併成一張，合併之後的 Metadata 已經是拼接畫面座標系，若要統計每一路個別來源的物件數量，必須在 `tiler` 之前（即 `infer` 輸出端，Metadata 仍保有各自 `padIndex()` 區分來源）掛載 probe。

## 五、與其他模組/範例的關係

- 動態多路來源建構與迴圈連接模式，與傳統多路範例的 `create_source_bin()` 迴圈概念一致。
- `.link({a,b},{c,d})` 動態 pad 連接語法見 [[DS710-SM-APP-01-CppAppsrcTest]]。
- probe 掛載位置選擇的考量對照 [[DS710-SM-APP-03-CppTest2]]。

## 相關筆記

- [[DS710-SM-APP-01-CppAppsrcTest]]
- [[DS710-SM-APP-03-CppTest2]]
